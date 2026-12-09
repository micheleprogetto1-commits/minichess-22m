#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "chess.hpp"

namespace fs = std::filesystem;

namespace {

constexpr int SEQ_LEN = 69;
constexpr int NUM_MOVES = 1968;
constexpr int MAX_BATCH = 64;
constexpr size_t TT_NUM_BUCKETS = 16384;  // 16384 * 4-way = 65536 posizioni in Zobrist TT

// =============================================================================
// 1. RISOLUZIONE AUTOMATICA DLL CUDA 13 / cuDNN 9 / ONNX RUNTIME SU WINDOWS
// =============================================================================
fs::path get_executable_dir() {
    wchar_t buf[4096];
    DWORD len = GetModuleFileNameW(nullptr, buf, 4096);
    if (len == 0 || len >= 4096) return fs::current_path();
    return fs::path(buf).parent_path();
}

void configure_dll_search_paths() {
    fs::path exe_dir = get_executable_dir();
    fs::path repo_root = exe_dir.parent_path();

    std::vector<fs::path> extra_dirs;
    extra_dirs.push_back(exe_dir);

    fs::path venv_torch_lib = repo_root / ".venv" / "Lib" / "site-packages" / "torch" / "lib";
    if (fs::is_directory(venv_torch_lib)) {
        extra_dirs.push_back(venv_torch_lib);
    }

    wchar_t cuda_env[2048];
    if (GetEnvironmentVariableW(L"CUDA_PATH", cuda_env, 2048) > 0) {
        fs::path cuda_bin = fs::path(cuda_env) / "bin";
        if (fs::is_directory(cuda_bin)) extra_dirs.push_back(cuda_bin);
    }

    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    std::wstring prepend_path;
    for (const auto& d : extra_dirs) {
        std::wstring ws = d.wstring();
        AddDllDirectory(ws.c_str());
        if (!prepend_path.empty()) prepend_path += L";";
        prepend_path += ws;
    }

    DWORD cur_len = GetEnvironmentVariableW(L"PATH", nullptr, 0);
    std::wstring cur_path(cur_len > 0 ? cur_len : 0, L'\0');
    if (cur_len > 0) {
        GetEnvironmentVariableW(L"PATH", cur_path.data(), cur_len);
        if (!cur_path.empty() && cur_path.back() == L'\0') cur_path.pop_back();
    }
    std::wstring new_path = prepend_path + L";" + cur_path;
    SetEnvironmentVariableW(L"PATH", new_path.c_str());
}

// =============================================================================
// 2. VOCABOLARIO UCI CANONICO (1968 MOSSE) + TABELLE LUT O(1) + FIX ARROCCO
// =============================================================================
struct MoveVocab {
    std::vector<std::string> id_to_uci;
    std::unordered_map<std::string, int> uci_to_id;
    std::array<int16_t, 64 * 64 * 8> white_lut{};
    std::array<int16_t, 64 * 64 * 8> black_lut{};
    int castle_ks_std = -1;
    int castle_ks_k2r = -1;
    int castle_qs_std = -1;
    int castle_qs_k2r = -1;

    static std::string flip_uci(const std::string& u) {
        std::string res = u;
        res[1] = static_cast<char>('9' - (u[1] - '0'));
        res[3] = static_cast<char>('9' - (u[3] - '0'));
        return res;
    }

    static std::vector<std::string> generate_canonical_vocab() {
        constexpr const char* files = "abcdefgh";
        constexpr char promos[4] = {'q', 'r', 'b', 'n'};
        std::vector<std::string> moves;
        moves.reserve(NUM_MOVES);

        for (int sq1 = 0; sq1 < 64; ++sq1) {
            int r1 = sq1 >> 3, f1 = sq1 & 7;
            for (int sq2 = 0; sq2 < 64; ++sq2) {
                if (sq1 == sq2) continue;
                int r2 = sq2 >> 3, f2 = sq2 & 7;
                int dr = std::abs(r2 - r1), df = std::abs(f2 - f1);
                if (dr == 0 || df == 0 || dr == df || (dr == 1 && df == 2) || (dr == 2 && df == 1)) {
                    std::string base(4, ' ');
                    base[0] = files[f1];
                    base[1] = static_cast<char>('1' + r1);
                    base[2] = files[f2];
                    base[3] = static_cast<char>('1' + r2);
                    moves.push_back(base);
                    if (((r1 == 6 && r2 == 7) || (r1 == 1 && r2 == 0)) && df <= 1) {
                        for (char p : promos) {
                            moves.push_back(base + p);
                        }
                    }
                }
            }
        }
        return moves;
    }

    MoveVocab() {
        fs::path exe_vocab = get_executable_dir() / "uci_vocab.txt";
        if (fs::is_regular_file(exe_vocab)) {
            std::ifstream in(exe_vocab);
            std::string line;
            while (std::getline(in, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
                    line.pop_back();
                if (!line.empty()) id_to_uci.push_back(line);
            }
        }
        if (static_cast<int>(id_to_uci.size()) != NUM_MOVES) {
            id_to_uci = generate_canonical_vocab();
        }
        uci_to_id.reserve(NUM_MOVES * 2);
        for (int i = 0; i < static_cast<int>(id_to_uci.size()); ++i) {
            uci_to_id[id_to_uci[i]] = i;
        }

        castle_ks_std = uci_to_id.at("e1g1");
        castle_ks_k2r = uci_to_id.at("e1h1");
        castle_qs_std = uci_to_id.at("e1c1");
        castle_qs_k2r = uci_to_id.at("e1a1");

        white_lut.fill(-1);
        black_lut.fill(-1);

        constexpr std::pair<chess::PieceType, const char*> promo_list[5] = {
            {chess::NO_PIECE, ""},
            {chess::QUEEN, "q"},
            {chess::ROOK, "r"},
            {chess::BISHOP, "b"},
            {chess::KNIGHT, "n"}
        };
        constexpr const char* files = "abcdefgh";

        for (int sq1 = 0; sq1 < 64; ++sq1) {
            int r1 = sq1 >> 3, f1 = sq1 & 7;
            for (int sq2 = 0; sq2 < 64; ++sq2) {
                if (sq1 == sq2) continue;
                int r2 = sq2 >> 3, f2 = sq2 & 7;
                std::string base(4, ' ');
                base[0] = files[f1];
                base[1] = static_cast<char>('1' + r1);
                base[2] = files[f2];
                base[3] = static_cast<char>('1' + r2);
                for (auto [pt, sfx] : promo_list) {
                    std::string u = base + sfx;
                    int key = (sq1 << 9) | (sq2 << 3) | static_cast<int>(pt);
                    auto it_w = uci_to_id.find(u);
                    if (it_w != uci_to_id.end()) white_lut[key] = static_cast<int16_t>(it_w->second);
                    auto it_b = uci_to_id.find(flip_uci(u));
                    if (it_b != uci_to_id.end()) black_lut[key] = static_cast<int16_t>(it_b->second);
                }
            }
        }
    }
};

const MoveVocab& get_vocab() {
    static const MoveVocab vocab{};
    return vocab;
}

struct SortedPolicyEntry {
    uint64_t zhash = 0;
    float wp = 0.5f;
    std::vector<chess::Move> moves;
    std::vector<float> priors;
};

// Identico a _compute_legal_priors + _prepare_sorted_entry in mcts_engine.py
SortedPolicyEntry prepare_sorted_entry(
    const chess::Board& board,
    const chess::MoveList& legal,
    const float* policy_logits,
    float wp_val
) {
    const auto& vocab = get_vocab();
    const int n = legal.size();
    SortedPolicyEntry out;
    out.zhash = board.zhash;
    out.wp = wp_val;

    if (n == 0) return out;
    if (n == 1) {
        out.moves = {legal[0]};
        out.priors = {1.0f};
        return out;
    }

    const auto& lut = (board.side == chess::WHITE) ? vocab.white_lut : vocab.black_lut;
    std::array<double, 256> logits{};
    double max_logit = -1e30;

    for (int i = 0; i < n; ++i) {
        chess::Move mv = legal[i];
        double lv = -1e9;
        if (board.cr != 0 && mv.is_castling()) {
            if ((mv.to() & 7) > (mv.from() & 7)) {
                double s1 = static_cast<double>(policy_logits[vocab.castle_ks_std]);
                double s2 = static_cast<double>(policy_logits[vocab.castle_ks_k2r]);
                lv = (s1 >= s2) ? s1 : s2;
            } else {
                double s1 = static_cast<double>(policy_logits[vocab.castle_qs_std]);
                double s2 = static_cast<double>(policy_logits[vocab.castle_qs_k2r]);
                lv = (s1 >= s2) ? s1 : s2;
            }
        } else {
            int key = (mv.from() << 9) | (mv.to() << 3) | static_cast<int>(mv.promotion());
            int mid = lut[key];
            if (mid >= 0) lv = static_cast<double>(policy_logits[mid]);
        }
        logits[i] = lv;
        if (lv > max_logit) max_logit = lv;
    }

    std::array<float, 256> raw_priors{};
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double shifted = std::clamp(logits[i] - max_logit, -80.0, 0.0);
        double p = std::exp(shifted);
        raw_priors[i] = static_cast<float>(p);
        sum += p;
    }

    if (sum <= 0.0 || !std::isfinite(sum)) {
        float uni = 1.0f / static_cast<float>(n);
        for (int i = 0; i < n; ++i) raw_priors[i] = uni;
    } else {
        float inv = static_cast<float>(1.0 / sum);
        for (int i = 0; i < n; ++i) raw_priors[i] *= inv;
    }

    std::array<int, 256> order{};
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.begin() + n, [&](int a, int b) {
        return raw_priors[a] > raw_priors[b];
    });

    out.moves.resize(n);
    out.priors.resize(n);
    for (int i = 0; i < n; ++i) {
        int idx = order[i];
        out.moves[i] = legal[idx];
        out.priors[i] = raw_priors[idx];
    }
    return out;
}

// =============================================================================
// 3. ZOBRIST TRANSPOSITION TABLE (4-WAY SET-ASSOCIATIVE CON LRU AGING)
// =============================================================================
class TranspositionTable {
public:
    struct Slot {
        uint64_t zhash = 0;
        uint32_t last_used = 0;
        float wp = 0.5f;
        std::vector<chess::Move> moves;
        std::vector<float> priors;
        bool occupied = false;
    };

    struct Bucket {
        std::array<Slot, 4> ways{};
    };

    TranspositionTable() : buckets_(TT_NUM_BUCKETS) {}

    void clear() {
        clock_ = 0;
        for (auto& b : buckets_) {
            for (auto& s : b.ways) {
                s.occupied = false;
                s.zhash = 0;
                s.last_used = 0;
                s.moves.clear();
                s.priors.clear();
            }
        }
    }

    const Slot* get(uint64_t zhash) noexcept {
        auto& b = buckets_[zhash & (TT_NUM_BUCKETS - 1)];
        for (auto& s : b.ways) {
            if (s.occupied && s.zhash == zhash) {
                s.last_used = ++clock_;
                return &s;
            }
        }
        return nullptr;
    }

    void put(const SortedPolicyEntry& entry) {
        auto& b = buckets_[entry.zhash & (TT_NUM_BUCKETS - 1)];
        Slot* target = nullptr;
        for (auto& s : b.ways) {
            if (s.occupied && s.zhash == entry.zhash) {
                target = &s;
                break;
            }
        }
        if (!target) {
            for (auto& s : b.ways) {
                if (!s.occupied) {
                    target = &s;
                    break;
                }
            }
        }
        if (!target) {
            target = &b.ways[0];
            for (int i = 1; i < 4; ++i) {
                if (b.ways[i].last_used < target->last_used) {
                    target = &b.ways[i];
                }
            }
        }
        target->occupied = true;
        target->zhash = entry.zhash;
        target->last_used = ++clock_;
        target->wp = entry.wp;
        target->moves = entry.moves;
        target->priors = entry.priors;
    }

private:
    std::vector<Bucket> buckets_;
    uint32_t clock_ = 0;
};

// =============================================================================
// 4. BACKEND ONNX RUNTIME GPU (CUDA Graphs + CudaPinned IoBinding / TensorRT EP)
// =============================================================================
class OnnxGpuBackend {
public:
    static constexpr std::array<int, 7> BUCKETS = {1, 8, 16, 24, 32, 48, 64};

    struct PinnedDeleter {
        OrtAllocator* alloc = nullptr;
        void operator()(void* p) const noexcept {
            if (p && alloc) alloc->Free(alloc, p);
        }
    };

    struct BucketBinding {
        int bs = 0;
        std::unique_ptr<void, PinnedDeleter> in_mem{nullptr, PinnedDeleter{}};
        std::unique_ptr<void, PinnedDeleter> out_p_mem{nullptr, PinnedDeleter{}};
        std::unique_ptr<void, PinnedDeleter> out_v_mem{nullptr, PinnedDeleter{}};
        int64_t* in_ptr = nullptr;
        float* out_p_ptr = nullptr;
        float* out_v_ptr = nullptr;
        Ort::Value in_val{nullptr};
        Ort::Value out_p_val{nullptr};
        Ort::Value out_v_val{nullptr};
        std::unique_ptr<Ort::IoBinding> binding;
        Ort::RunOptions run_opts;
    };

    OnnxGpuBackend()
        : env_(ORT_LOGGING_LEVEL_ERROR, "MiniChessUCI"),
          cpu_mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {}

    ~OnnxGpuBackend() {
        clear_buckets();
    }

    void load(const fs::path& model_path, bool prefer_trt = false) {
        if (!fs::is_regular_file(model_path)) {
            throw std::runtime_error("File modello ONNX non trovato: " + model_path.string());
        }

        clear_buckets();
        session_.reset();
        pinned_alloc_.reset();

        if (prefer_trt) {
            if (try_init_session(model_path, /*trt=*/true, /*cuda_graph=*/false)) {
                loaded_path_ = fs::weakly_canonical(model_path);
                return;
            }
        }

        // 1) Tenta CUDA EP con CUDA Graphs + CudaPinned IoBinding (zero overhead lancio kernel WDDM)
        if (try_init_session(model_path, /*trt=*/false, /*cuda_graph=*/true)) {
            loaded_path_ = fs::weakly_canonical(model_path);
            return;
        }

        // 2) Fallback CUDA EP standard con CudaPinned IoBinding
        if (try_init_session(model_path, /*trt=*/false, /*cuda_graph=*/false)) {
            loaded_path_ = fs::weakly_canonical(model_path);
            return;
        }

        // 3) Fallback CPU EP
        Ort::SessionOptions cpu_opts;
        cpu_opts.SetIntraOpNumThreads(2);
        cpu_opts.SetInterOpNumThreads(1);
        cpu_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        std::wstring wpath = model_path.wstring();
        session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), cpu_opts);
        active_ep_ = "CPU";
        cuda_graph_on_ = false;
        loaded_path_ = fs::weakly_canonical(model_path);
    }

    [[nodiscard]] bool is_loaded_for(const fs::path& p) const {
        if (!session_) return false;
        std::error_code ec;
        return fs::weakly_canonical(p, ec) == loaded_path_;
    }

    [[nodiscard]] const std::string& active_ep() const noexcept { return active_ep_; }

    void eval_raw(const int64_t* tokens_in, int batch_size, float* policy_out, float* wp_out) {
        if (!session_ || batch_size <= 0) return;

        if (batch_size <= MAX_BATCH && bucket_lut_[batch_size] >= 0) {
            auto& b = buckets_[bucket_lut_[batch_size]];
            std::memcpy(b.in_ptr, tokens_in, static_cast<size_t>(batch_size) * SEQ_LEN * sizeof(int64_t));
            session_->Run(b.run_opts, *b.binding);
            b.binding->SynchronizeOutputs();
            std::memcpy(policy_out, b.out_p_ptr, static_cast<size_t>(batch_size) * NUM_MOVES * sizeof(float));
            std::memcpy(wp_out, b.out_v_ptr, static_cast<size_t>(batch_size) * sizeof(float));
            return;
        }

        Ort::RunOptions adhoc_opts;
        if (cuda_graph_on_) {
            adhoc_opts.AddConfigEntry("gpu_graph_id", "-1");
        }

        const std::array<int64_t, 2> in_shape = {batch_size, SEQ_LEN};
        const std::array<int64_t, 2> out_p_shape = {batch_size, NUM_MOVES};
        const std::array<int64_t, 1> out_v_shape = {batch_size};

        Ort::Value in_tensor = Ort::Value::CreateTensor<int64_t>(
            cpu_mem_,
            const_cast<int64_t*>(tokens_in),
            static_cast<size_t>(batch_size) * SEQ_LEN,
            in_shape.data(),
            in_shape.size()
        );

        std::array<Ort::Value, 2> out_tensors = {
            Ort::Value::CreateTensor<float>(
                cpu_mem_,
                policy_out,
                static_cast<size_t>(batch_size) * NUM_MOVES,
                out_p_shape.data(),
                out_p_shape.size()
            ),
            Ort::Value::CreateTensor<float>(
                cpu_mem_,
                wp_out,
                static_cast<size_t>(batch_size),
                out_v_shape.data(),
                out_v_shape.size()
            )
        };

        static constexpr const char* in_names[1] = {"board_tokens"};
        static constexpr const char* out_names[2] = {"policy_logits", "value_wp"};

        session_->Run(
            adhoc_opts,
            in_names,
            &in_tensor,
            1,
            out_names,
            out_tensors.data(),
            2
        );
    }

private:
    void clear_buckets() {
        buckets_.clear();
        bucket_lut_.fill(-1);
    }

    bool try_init_session(const fs::path& model_path, bool use_trt, bool use_cuda_graph) {
        try {
            clear_buckets();
            session_.reset();
            pinned_alloc_.reset();

            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(1);
            opts.SetInterOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            if (use_trt) {
                OrtTensorRTProviderOptions trt_opts{};
                trt_opts.device_id = 0;
                trt_opts.trt_fp16_enable = 1;
                trt_opts.trt_max_workspace_size = 2ULL * 1024ULL * 1024ULL * 1024ULL;
                opts.AppendExecutionProvider_TensorRT(trt_opts);
            } else {
                Ort::CUDAProviderOptions cuda_opts;
                cuda_opts.Update({
                    {"device_id", "0"},
                    {"cudnn_conv_algo_search", "HEURISTIC"},
                    {"do_copy_in_default_stream", "1"},
                    {"enable_cuda_graph", use_cuda_graph ? "1" : "0"}
                });
                opts.AppendExecutionProvider_CUDA_V2(*cuda_opts);
            }

            std::wstring wpath = model_path.wstring();
            session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), opts);
            cuda_graph_on_ = (!use_trt && use_cuda_graph);
            active_ep_ = use_trt ? "TensorRT" : (use_cuda_graph ? "CUDA+Graph" : "CUDA");

            // Alloca memoria host DMA-pinned ("CudaPinned") e pre-cattura i grafi CUDA per ogni bucket
            Ort::MemoryInfo pinned_info("CudaPinned", OrtArenaAllocator, 0, OrtMemTypeCPUInput);
            pinned_alloc_ = std::make_unique<Ort::Allocator>(*session_, pinned_info);
            OrtAllocator* raw_alloc = static_cast<OrtAllocator*>(*pinned_alloc_);
            const OrtMemoryInfo* mem_info_ptr = pinned_alloc_->GetInfo();

            buckets_.resize(BUCKETS.size());
            for (size_t idx = 0; idx < BUCKETS.size(); ++idx) {
                int bsz = BUCKETS[idx];
                auto& b = buckets_[idx];
                b.bs = bsz;

                size_t in_bytes = static_cast<size_t>(bsz) * SEQ_LEN * sizeof(int64_t);
                size_t out_p_bytes = static_cast<size_t>(bsz) * NUM_MOVES * sizeof(float);
                size_t out_v_bytes = static_cast<size_t>(bsz) * sizeof(float);

                b.in_mem = std::unique_ptr<void, PinnedDeleter>(raw_alloc->Alloc(raw_alloc, in_bytes), PinnedDeleter{raw_alloc});
                b.out_p_mem = std::unique_ptr<void, PinnedDeleter>(raw_alloc->Alloc(raw_alloc, out_p_bytes), PinnedDeleter{raw_alloc});
                b.out_v_mem = std::unique_ptr<void, PinnedDeleter>(raw_alloc->Alloc(raw_alloc, out_v_bytes), PinnedDeleter{raw_alloc});

                b.in_ptr = static_cast<int64_t*>(b.in_mem.get());
                b.out_p_ptr = static_cast<float*>(b.out_p_mem.get());
                b.out_v_ptr = static_cast<float*>(b.out_v_mem.get());
                std::memset(b.in_ptr, 0, in_bytes);

                const std::array<int64_t, 2> in_shape = {bsz, SEQ_LEN};
                const std::array<int64_t, 2> out_p_shape = {bsz, NUM_MOVES};
                const std::array<int64_t, 1> out_v_shape = {bsz};

                b.in_val = Ort::Value::CreateTensor<int64_t>(
                    mem_info_ptr, b.in_ptr, static_cast<size_t>(bsz) * SEQ_LEN, in_shape.data(), in_shape.size()
                );
                b.out_p_val = Ort::Value::CreateTensor<float>(
                    mem_info_ptr, b.out_p_ptr, static_cast<size_t>(bsz) * NUM_MOVES, out_p_shape.data(), out_p_shape.size()
                );
                b.out_v_val = Ort::Value::CreateTensor<float>(
                    mem_info_ptr, b.out_v_ptr, static_cast<size_t>(bsz), out_v_shape.data(), out_v_shape.size()
                );

                b.binding = std::make_unique<Ort::IoBinding>(*session_);
                b.binding->BindInput("board_tokens", b.in_val);
                b.binding->BindOutput("policy_logits", b.out_p_val);
                b.binding->BindOutput("value_wp", b.out_v_val);

                if (cuda_graph_on_) {
                    std::string gid = std::to_string(bsz);
                    b.run_opts.AddConfigEntry("gpu_graph_id", gid.c_str());
                }

                // 2 passate di warmup: passata 1 cattura il CUDA Graph, passata 2 verifica il replay
                for (int w = 0; w < 2; ++w) {
                    session_->Run(b.run_opts, *b.binding);
                    b.binding->SynchronizeOutputs();
                }
                bucket_lut_[bsz] = static_cast<int>(idx);
            }
            return true;
        } catch (...) {
            clear_buckets();
            session_.reset();
            pinned_alloc_.reset();
            return false;
        }
    }

    Ort::Env env_;
    Ort::MemoryInfo cpu_mem_;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::Allocator> pinned_alloc_;
    std::vector<BucketBinding> buckets_;
    std::array<int, MAX_BATCH + 1> bucket_lut_{};
    fs::path loaded_path_;
    std::string active_ep_ = "None";
    bool cuda_graph_on_ = false;
};

// =============================================================================
// 5. ALBERO MCTS / PUCT CON DOUBLE BUFFERING CPU/GPU, SOLVER ESATTO E CONTEMPT
// =============================================================================
enum class ProvenState : uint8_t {
    UNPROVEN = 0,
    PROVEN_WIN = 1,   // Vittoria forzata per il giocatore al tratto nel nodo
    PROVEN_LOSS = 2,  // Sconfitta forzata per il giocatore al tratto nel nodo
    PROVEN_DRAW = 3   // Patta forzata con gioco ottimale da ambo i lati
};

struct MCTSNode {
    chess::Move move{};
    float prior = 0.0f;
    int32_t visits = 0;
    int32_t virtual_loss = 0;
    double value_sum = 0.0;
    uint64_t zhash = 0;
    uint16_t next_unvis_idx = 0;
    uint16_t mate_plies = 0;
    int8_t in_flight_slot = -1;
    bool is_expanded = false;
    ProvenState proven_state = ProvenState::UNPROVEN;
    bool proven_by_rep = false;

    std::vector<chess::Move> legal_moves;
    std::vector<float> priors;
    std::vector<std::unique_ptr<MCTSNode>> children;

    MCTSNode() = default;
    MCTSNode(chess::Move mv, float pr) : move(mv), prior(pr) {}

    [[nodiscard]] bool is_proven() const noexcept {
        return proven_state != ProvenState::UNPROVEN;
    }

    void mark_proven(ProvenState st, uint16_t plies, bool by_rep = false) noexcept {
        proven_state = st;
        mate_plies = plies;
        proven_by_rep = by_rep;
    }

    [[nodiscard]] MCTSNode* find_child(chess::Move mv) const noexcept {
        for (const auto& ch : children) {
            if (ch->move == mv) return ch.get();
        }
        return nullptr;
    }

    [[nodiscard]] std::unique_ptr<MCTSNode> detach_child(chess::Move mv) noexcept {
        for (auto& ch : children) {
            if (ch && ch->move == mv) {
                return std::move(ch);
            }
        }
        return nullptr;
    }
};

struct UniqueLeafReq {
    uint64_t zhash = 0;
    chess::Board board;
    chess::MoveList legal;
    float mat_wp = 0.5f;
};

struct PendingPath {
    std::vector<MCTSNode*> nodes;
    MCTSNode* leaf = nullptr;
    int uniq_idx = 0;
};

enum class SlotState : uint8_t { IDLE = 0, QUEUED = 1, RUNNING = 2, DONE = 3 };

struct DoubleBufferSlot {
    SlotState state = SlotState::IDLE;
    int count = 0;
    int padded_bs = 0;
    std::vector<int64_t> tokens;
    std::vector<float> policy;
    std::vector<float> wp;
    std::vector<UniqueLeafReq> uniq;
    std::vector<PendingPath> paths;
    std::unordered_map<uint64_t, int> zh_to_idx;
    std::unordered_map<MCTSNode*, int> leaf_to_idx;

    DoubleBufferSlot()
        : tokens(MAX_BATCH * SEQ_LEN, 0),
          policy(MAX_BATCH * NUM_MOVES, 0.0f),
          wp(MAX_BATCH, 0.0f) {}

    void reset_cpu() {
        count = 0;
        padded_bs = 0;
        uniq.clear();
        paths.clear();
        zh_to_idx.clear();
        leaf_to_idx.clear();
    }
};

int round_gpu_bucket(int k) noexcept {
    if (k <= 1) return 1;
    if (k <= 8) return 8;
    if (k <= 16) return 16;
    if (k <= 24) return 24;
    if (k <= 32) return 32;
    if (k <= 48) return 48;
    return 64;
}

class NativeMCTSEngine {
public:
    NativeMCTSEngine() {
        worker_ = std::thread([this]() { gpu_worker_loop(); });
    }

    ~NativeMCTSEngine() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            shutdown_ = true;
        }
        cv_req_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    void set_model_path(const std::string& path) {
        if (path != model_path_str_) {
            model_path_str_ = path;
            reset_tree(true);
        }
    }

    void set_mat_weight(float mw) {
        mw = std::clamp(mw, 0.0f, 1.0f);
        if (std::abs(mw - mat_weight_) > 1e-6f) {
            mat_weight_ = mw;
            reset_tree(true);
        }
    }

    void set_contempt(float c) {
        // Se passato in centipawn (es. |c| > 1.0), converte morbidamente in delta winprob
        if (std::abs(c) > 1.0f) {
            c = std::clamp(c * 0.001f, -0.45f, 0.45f);
        } else {
            c = std::clamp(c, -0.45f, 0.45f);
        }
        if (std::abs(c - contempt_) > 1e-6f) {
            contempt_ = c;
            reset_tree(false);
        }
    }

    void set_batch_size(int bs) {
        batch_size_ = std::clamp(bs, 1, MAX_BATCH);
    }

    void set_double_buffer(bool db) { double_buffer_ = db; }
    void set_c_puct_init(float cp) { c_puct_init_ = std::max(0.0f, cp); }
    void set_c_puct_factor(float cf) { c_puct_factor_ = std::max(0.0f, cf); }
    void set_c_puct_base(float cb) { c_puct_base_ = std::max(1.0f, cb); }
    void set_fpu_reduction(float fpu) { fpu_reduction_ = std::clamp(fpu, 0.0f, 1.0f); }
    void set_early_stop(bool es) noexcept { early_stop_ = es; }
    void set_prefer_trt(bool trt) {
        if (trt != prefer_trt_) {
            prefer_trt_ = trt;
            force_reload_ = true;
        }
    }

    fs::path resolve_model_path() const {
        fs::path p(model_path_str_);
        if (fs::is_regular_file(p)) return p;
        fs::path repo_rel = get_executable_dir().parent_path() / p;
        if (fs::is_regular_file(repo_rel)) return repo_rel;
        return p;
    }

    void ensure_ready() {
        fs::path resolved = resolve_model_path();
        if (force_reload_ || !backend_.is_loaded_for(resolved)) {
            backend_.load(resolved, prefer_trt_);
            force_reload_ = false;
            reset_tree(true);
        }
    }

    const std::string& active_ep() const noexcept { return backend_.active_ep(); }
    [[nodiscard]] chess::Move last_chosen_move() const noexcept { return last_chosen_move_; }
    [[nodiscard]] bool double_buffer() const noexcept { return double_buffer_; }
    [[nodiscard]] bool early_stop() const noexcept { return early_stop_; }

    void reset_tree(bool clear_cache) {
        saved_root_.reset();
        has_saved_board_ = false;
        saved_base_zhash_ = 0;
        saved_move_history_.clear();
        saved_hash_counts_.clear();
        last_chosen_move_ = chess::Move{};
        if (clear_cache) tt_.clear();
    }

    struct SearchResult {
        chess::Move best_move{};
        float win_prob = 0.5f;
        double elapsed_ms = 0.0;
        int total_sims = 0;
        int total_evals = 0;
        int max_depth = 1;
        int mate_score = 0;  // >0 matto forzato in N mosse per noi, <0 matto subito in N mosse
        bool early_stopped = false;
    };

    SearchResult search(
        const chess::Board& root_board_in,
        uint64_t base_zhash,
        const std::vector<chess::Move>& game_moves,
        const std::unordered_map<uint64_t, int>& game_hash_counts_in,
        int target_nodes,
        int movetime_ms,
        std::atomic<bool>& stop_flag
    ) {
        auto t0 = std::chrono::steady_clock::now();
        ensure_ready();

        SearchResult res{};
        chess::Board board = root_board_in;
        chess::MoveList root_legal;
        board.generate_legal_moves(root_legal);

        if (root_legal.empty()) {
            res.win_prob = board.in_check() ? 0.0f : 0.5f;
            reset_tree(false);
            res.elapsed_ms = elapsed_since_ms(t0);
            return res;
        }

        const uint64_t root_zh = board.zhash;
        const chess::Color root_color = board.side;

        std::unordered_map<uint64_t, int> fallback_counts;
        const std::unordered_map<uint64_t, int>* counts_ptr = &game_hash_counts_in;
        if (auto it_r = game_hash_counts_in.find(root_zh); it_r == game_hash_counts_in.end() || it_r->second <= 0) {
            fallback_counts = game_hash_counts_in;
            fallback_counts[root_zh] = 1;
            counts_ptr = &fallback_counts;
        }
        const auto& game_hash_counts = *counts_ptr;

        std::unique_ptr<MCTSNode> root = obtain_root(board, base_zhash, game_moves, game_hash_counts);
        root->zhash = root_zh;

        // 1. Controllo immediato Matto in 1 alla radice
        chess::Move m1 = board.find_immediate_mate();
        if (!m1.is_null()) {
            res.best_move = m1;
            res.win_prob = 1.0f;
            res.total_sims = 1;
            res.total_evals = 1;
            res.mate_score = 1;
            save_root_state(std::move(root), board, base_zhash, game_moves, game_hash_counts, m1);
            res.elapsed_ms = elapsed_since_ms(t0);
            return res;
        }

        // 2. Mossa forzata unica (senza sprecare simulazioni se movetime o EarlyStop attivo)
        if (root_legal.size() == 1 && (movetime_ms > 0 || early_stop_)) {
            chess::Move only_mv = root_legal[0];
            float wp = 0.5f;
            if (MCTSNode* ch = root->find_child(only_mv); ch && ch->visits > 0) {
                wp = static_cast<float>(1.0 - ch->value_sum / ch->visits);
            } else if (root->visits > 0) {
                wp = static_cast<float>(root->value_sum / root->visits);
            } else if (const auto* cached = tt_.get(root_zh)) {
                wp = cached->wp;
            }
            res.best_move = only_mv;
            res.win_prob = std::clamp(wp, 0.0f, 1.0f);
            res.total_sims = 1;
            res.total_evals = 1;
            res.early_stopped = (target_nodes > 1);
            save_root_state(std::move(root), board, base_zhash, game_moves, game_hash_counts, only_mv);
            res.elapsed_ms = elapsed_since_ms(t0);
            return res;
        }

        // 3. Espansione radice se non già espansa via Tree Reuse
        if (!root->is_expanded) {
            root->children.clear();
            if (const auto* cached = tt_.get(root_zh)) {
                expand_node(root.get(), cached->moves, cached->priors);
                root->visits = 1;
                root->value_sum = cached->wp;
            } else {
                alignas(64) int64_t tok[SEQ_LEN];
                alignas(64) float p_logits[NUM_MOVES];
                float raw_wp = 0.5f;
                board.encode_tokens(tok);
                backend_.eval_raw(tok, 1, p_logits, &raw_wp);
                res.total_evals += 1;

                float blended_wp = blend_material(board, raw_wp);
                SortedPolicyEntry entry = prepare_sorted_entry(board, root_legal, p_logits, blended_wp);
                tt_.put(entry);
                expand_node(root.get(), entry.moves, entry.priors);
                root->visits = 1;
                root->value_sum = blended_wp;
            }
        }

        const bool use_movetime = (movetime_ms > 0);
        const double deadline_ms = use_movetime ? std::max(1.0, static_cast<double>(movetime_ms) - 4.0) : 1e18;
        const int max_sims = (target_nodes > 0) ? target_nodes : (use_movetime ? 10'000'000 : 800);

        int sims_launched = 0;
        int sims_completed = 0;
        int max_seldepth = 1;
        bool early_stop_triggered = false;
        slots_[0].reset_cpu();
        slots_[1].reset_cpu();
        bool slot_active[2] = {false, false};

        auto should_continue = [&]() noexcept -> bool {
            if (stop_flag.load(std::memory_order_relaxed)) return false;
            if (early_stop_triggered) return false;
            if (root->is_proven()) return false;
            if (sims_launched >= max_sims) return false;
            if (use_movetime && elapsed_since_ms(t0) >= deadline_ms) return false;
            return true;
        };

        auto finish_backprop = [&](const std::vector<MCTSNode*>& p, float lv) noexcept {
            backprop(p, lv, root_color);
            ++sims_completed;
        };

        // Raccoglie fino a `wave_target_bs` foglie GPU uniche per lo slot `s`
        auto collect_wave = [&](int s, int wave_target_bs) {
            DoubleBufferSlot& slot = slots_[s];
            slot.reset_cpu();
            slot.uniq.reserve(wave_target_bs);
            slot.paths.reserve(wave_target_bs * 2);

            const int max_wave_steps = wave_target_bs * 5;
            const int max_cross_collisions = std::max(8, wave_target_bs);
            int wave_steps = 0;
            int cross_collisions = 0;
            const int other_s = s ^ 1;

            std::vector<std::vector<MCTSNode*>> deflected_paths;
            deflected_paths.reserve(max_cross_collisions);

            std::array<chess::Move, 256> pushed_moves{};
            std::array<chess::UndoInfo, 256> undos{};
            std::array<uint64_t, 256> path_hashes{};

            while (
                should_continue() &&
                static_cast<int>(slot.uniq.size()) < wave_target_bs &&
                static_cast<int>(slot.paths.size()) < wave_target_bs * 2 &&
                wave_steps < max_wave_steps &&
                cross_collisions < max_cross_collisions
            ) {
                ++sims_launched;
                ++wave_steps;

                MCTSNode* node = root.get();
                node->virtual_loss += 1;
                std::vector<MCTSNode*> path;
                path.reserve(32);
                path.push_back(node);

                int pushed = 0;
                int n_path_hashes = 0;
                int path_rep_start = 0;
                bool allow_game_rep = true;
                bool rep_draw = false;

                while (node->is_expanded && !node->is_proven() && !node->legal_moves.empty() && pushed < 250) {
                    const double node_draw_q = static_cast<double>(draw_value_for_side(board.side, root_color));
                    MCTSNode* child = select_child(node, node_draw_q, /*is_root=*/(pushed == 0));
                    if (!child) break;
                    chess::Move mv = child->move;
                    const uint8_t prev_cr = board.cr;
                    board.make_move(mv, undos[pushed]);
                    pushed_moves[pushed] = mv;
                    ++pushed;

                    child->virtual_loss += 1;
                    path.push_back(child);
                    node = child;

                    if (node->is_proven()) break;
                    if (node->zhash == 0) node->zhash = board.zhash;

                    // Una mossa di pedone, cattura o perdita di diritto d'arrocco azzera il dominio di ripetizione
                    if (board.halfmove_clock == 0 || board.cr != prev_cr) {
                        allow_game_rep = false;
                        path_rep_start = n_path_hashes;
                    }

                    uint64_t zh = node->zhash;
                    int prev_occ = 0;
                    if (allow_game_rep) {
                        if (auto it_g = game_hash_counts.find(zh); it_g != game_hash_counts.end()) {
                            prev_occ += it_g->second;
                        }
                    }
                    for (int hi = path_rep_start; hi < n_path_hashes; ++hi) {
                        if (path_hashes[hi] == zh) ++prev_occ;
                    }
                    // PROVEN_DRAW riservato solo a 3-fold effettiva (prev_occ >= 2) o 50 mosse (halfmove_clock >= 100).
                    // Una ripetizione 2-fold (prev_occ == 1) restituisce 0.5 - contempt (lato radice) ma resta UNPROVEN,
                    // così non propaga PROVEN_DRAW verso la radice né spegne l'esplorazione sui rami alternativi.
                    if (prev_occ >= 1) {
                        if (board.is_checkmate()) {
                            node->mark_proven(ProvenState::PROVEN_LOSS, 0);
                        } else if (prev_occ >= 2) {
                            node->mark_proven(ProvenState::PROVEN_DRAW, 0, /*by_rep=*/true);
                        } else if (board.halfmove_clock >= 100) {
                            node->mark_proven(ProvenState::PROVEN_DRAW, 0, /*by_rep=*/false);
                        } else {
                            rep_draw = true;
                        }
                        break;
                    }
                    path_hashes[n_path_hashes++] = zh;
                }

                if (pushed > max_seldepth) max_seldepth = pushed;

                // Se collide con una foglia nell'ALTRO buffer GPU, mantiene temporaneamente
                // la virtual loss per deviare la prossima sonda PUCT su rami diversi, poi la annulla a fine onda.
                if (!rep_draw && !node->is_proven() && node->in_flight_slot == other_s) {
                    deflected_paths.push_back(std::move(path));
                    --sims_launched;
                    ++cross_collisions;
                    for (int i = pushed - 1; i >= 0; --i) {
                        board.unmake_move(pushed_moves[i], undos[i]);
                    }
                    continue;
                }

                if (rep_draw) {
                    finish_backprop(path, draw_value_for_side(board.side, root_color));
                } else if (node->is_proven()) {
                    float tv = 0.5f;
                    if (node->proven_state == ProvenState::PROVEN_WIN) {
                        tv = 1.0f;
                    } else if (node->proven_state == ProvenState::PROVEN_LOSS) {
                        tv = 0.0f;
                    } else {
                        tv = draw_value_for_side(board.side, root_color);
                    }
                    finish_backprop(path, tv);
                } else if (auto it_seen = slot.leaf_to_idx.find(node); it_seen != slot.leaf_to_idx.end()) {
                    slot.paths.push_back(PendingPath{std::move(path), node, it_seen->second});
                } else {
                    if (node->zhash == 0) node->zhash = board.zhash;
                    uint64_t zh = node->zhash;

                    if (board.is_insufficient_material()) {
                        node->mark_proven(ProvenState::PROVEN_DRAW, 0);
                        finish_backprop(path, draw_value_for_side(board.side, root_color));
                    } else if (board.halfmove_clock < 100 && tt_.get(zh) != nullptr) {
                        const auto* cached = tt_.get(zh);
                        expand_node(node, cached->moves, cached->priors);
                        finish_backprop(path, cached->wp);
                    } else {
                        chess::MoveList legal_leaf;
                        board.generate_legal_moves(legal_leaf);
                        if (legal_leaf.empty()) {
                            if (board.in_check()) {
                                node->mark_proven(ProvenState::PROVEN_LOSS, 0);
                                finish_backprop(path, 0.0f);
                            } else {
                                node->mark_proven(ProvenState::PROVEN_DRAW, 0);
                                finish_backprop(path, draw_value_for_side(board.side, root_color));
                            }
                        } else if (board.halfmove_clock >= 100) {
                            node->mark_proven(ProvenState::PROVEN_DRAW, 0);
                            finish_backprop(path, draw_value_for_side(board.side, root_color));
                        } else if (has_mate_in_one(board, legal_leaf)) {
                            node->mark_proven(ProvenState::PROVEN_WIN, 1);
                            finish_backprop(path, 1.0f);
                        } else {
                            int uidx = 0;
                            if (auto it_zh = slot.zh_to_idx.find(zh); it_zh != slot.zh_to_idx.end()) {
                                uidx = it_zh->second;
                            } else {
                                uidx = static_cast<int>(slot.uniq.size());
                                slot.zh_to_idx[zh] = uidx;
                                board.encode_tokens(&slot.tokens[static_cast<size_t>(uidx) * SEQ_LEN]);
                                float m_wp = (mat_weight_ != 0.0f) ? board.material_wp() : 0.5f;
                                slot.uniq.push_back(UniqueLeafReq{zh, board, legal_leaf, m_wp});
                            }
                            node->in_flight_slot = static_cast<int8_t>(s);
                            slot.leaf_to_idx[node] = uidx;
                            slot.paths.push_back(PendingPath{std::move(path), node, uidx});
                        }
                    }
                }

                for (int i = pushed - 1; i >= 0; --i) {
                    board.unmake_move(pushed_moves[i], undos[i]);
                }
            }

            for (const auto& dp : deflected_paths) {
                cancel_virtual_loss(dp);
            }

            if (!early_stop_triggered && can_early_stop(root.get(), sims_completed, max_sims, target_nodes)) {
                early_stop_triggered = true;
            }

            slot.count = static_cast<int>(slot.uniq.size());
            if (slot.count > 0) {
                slot.padded_bs = round_gpu_bucket(slot.count);
                if (slot.padded_bs > slot.count) {
                    std::memset(
                        &slot.tokens[static_cast<size_t>(slot.count) * SEQ_LEN],
                        0,
                        static_cast<size_t>(slot.padded_bs - slot.count) * SEQ_LEN * sizeof(int64_t)
                    );
                }
            }
        };

        auto retire_wave = [&](int s) {
            wait_slot(s);
            DoubleBufferSlot& slot = slots_[s];
            const int n_u = slot.count;
            res.total_evals += n_u;

            std::vector<SortedPolicyEntry> entries(n_u);
            for (int i = 0; i < n_u; ++i) {
                const auto& uitem = slot.uniq[i];
                float neural_wp = slot.wp[i];
                float wp_val = (mat_weight_ != 0.0f)
                                   ? ((1.0f - mat_weight_) * neural_wp + mat_weight_ * uitem.mat_wp)
                                   : neural_wp;
                entries[i] = prepare_sorted_entry(
                    uitem.board,
                    uitem.legal,
                    &slot.policy[static_cast<size_t>(i) * NUM_MOVES],
                    wp_val
                );
                tt_.put(entries[i]);
            }

            for (auto& pp : slot.paths) {
                pp.leaf->in_flight_slot = -1;
                const auto& ent = entries[pp.uniq_idx];
                if (!pp.leaf->is_expanded && !pp.leaf->is_proven()) {
                    expand_node(pp.leaf, ent.moves, ent.priors);
                }
                finish_backprop(pp.nodes, ent.wp);
            }

            slot.reset_cpu();
            slot_active[s] = false;

            if (!early_stop_triggered && can_early_stop(root.get(), sims_completed, max_sims, target_nodes)) {
                early_stop_triggered = true;
            }
        };

        if (double_buffer_) {
            // Bootstrap sincrono rapido sulla prima onda a freddo (popola subito i Q-value dei candidati
            // principali alla radice prima di avviare il double buffering sovrapposto)
            if (root->children.empty() && max_sims > batch_size_) {
                const int boot_bs = std::min(batch_size_, 16);
                collect_wave(0, boot_bs);
                if (slots_[0].count > 0) {
                    backend_.eval_raw(
                        slots_[0].tokens.data(),
                        slots_[0].padded_bs,
                        slots_[0].policy.data(),
                        slots_[0].wp.data()
                    );
                    retire_wave(0);
                }
            }

            // Pipeline Double-Buffered CPU <-> GPU:
            int cur = 0;
            if (should_continue()) {
                collect_wave(cur, batch_size_);
                if (slots_[cur].count > 0) {
                    submit_slot(cur);
                    slot_active[cur] = true;
                }
            }

            while (slot_active[0] || slot_active[1] || should_continue()) {
                int nxt = cur ^ 1;
                if (should_continue() && !slot_active[nxt]) {
                    collect_wave(nxt, batch_size_);
                }

                if (slot_active[cur]) {
                    wait_slot(cur);
                    if (slots_[nxt].count > 0 && !slot_active[nxt]) {
                        submit_slot(nxt);
                        slot_active[nxt] = true;
                    }
                    retire_wave(cur);
                    cur = nxt;
                } else if (slots_[nxt].count > 0) {
                    submit_slot(nxt);
                    slot_active[nxt] = true;
                    cur = nxt;
                } else if (!should_continue()) {
                    break;
                }
            }
        } else {
            // Modalità Single-Buffered causale diretta (zero latenza mutex/thread e zero collisioni cross-slot)
            while (should_continue()) {
                collect_wave(0, batch_size_);
                if (slots_[0].count > 0) {
                    backend_.eval_raw(
                        slots_[0].tokens.data(),
                        slots_[0].padded_bs,
                        slots_[0].policy.data(),
                        slots_[0].wp.data()
                    );
                    retire_wave(0);
                } else if (!should_continue()) {
                    break;
                }
            }
        }

        // Selezione mossa finale Solver-Aware + (visits, q_root, prior):
        // 1) PROVEN_LOSS nel figlio (vittoria forzata per la radice): matto più corto (mate_plies minimo).
        // 2) Se esistono patte forzate reali (PROVEN_DRAW: stallo, mat. insuff., 50 mosse, 3-fold effettiva):
        //    evita stalli/ripetizioni scegliendo la migliore mossa UNPROVEN credibile, e ripiega su PROVEN_DRAW
        //    solo se la posizione è realmente deteriorata (sotto draw_bailout_q) o priva di alternative UNPROVEN.
        // 3) Posizione normale senza stati provati: standard (visits, q_root, prior).
        // 4) Sconfitta forzata su tutti i rami (PROVEN_WIN nel figlio): massimizza mate_plies (resistenza massima).
        const double draw_root_q = static_cast<double>(draw_value_for_side(root_color, root_color));
        const double draw_bailout_q = std::max(0.05, draw_root_q - 0.07);
        auto is_better_std = [](const MCTSNode* a, double qa, const MCTSNode* b, double qb) noexcept -> bool {
            if (!b) return true;
            if (a->visits != b->visits) return a->visits > b->visits;
            if (std::abs(qa - qb) > 1e-12) return qa > qb;
            return a->prior > b->prior;
        };

        MCTSNode* best_win_ch = nullptr;
        double best_win_q = -1.0;

        MCTSNode* best_unproven_ch = nullptr;
        double best_unproven_q = -1.0;

        MCTSNode* best_draw_ch = nullptr;
        double best_draw_q = -1.0;

        MCTSNode* best_loss_ch = nullptr;
        double best_loss_q = -1.0;

        for (const auto& ch_ptr : root->children) {
            MCTSNode* ch = ch_ptr.get();
            double q_root = (ch->visits > 0) ? (1.0 - ch->value_sum / ch->visits) : 0.0;

            if (ch->proven_state == ProvenState::PROVEN_LOSS) {
                bool better = false;
                if (!best_win_ch) {
                    better = true;
                } else if (ch->mate_plies != best_win_ch->mate_plies) {
                    better = ch->mate_plies < best_win_ch->mate_plies;
                } else {
                    better = is_better_std(ch, q_root, best_win_ch, best_win_q);
                }
                if (better) {
                    best_win_ch = ch;
                    best_win_q = q_root;
                }
            } else if (ch->proven_state == ProvenState::PROVEN_DRAW) {
                if (is_better_std(ch, draw_root_q, best_draw_ch, best_draw_q)) {
                    best_draw_ch = ch;
                    best_draw_q = draw_root_q;
                }
            } else if (ch->proven_state == ProvenState::UNPROVEN) {
                if (is_better_std(ch, q_root, best_unproven_ch, best_unproven_q)) {
                    best_unproven_ch = ch;
                    best_unproven_q = q_root;
                }
            } else {  // ProvenState::PROVEN_WIN per l'avversario => sconfitta forzata per la radice
                bool better = false;
                if (!best_loss_ch) {
                    better = true;
                } else if (ch->mate_plies != best_loss_ch->mate_plies) {
                    better = ch->mate_plies > best_loss_ch->mate_plies;
                } else {
                    better = is_better_std(ch, q_root, best_loss_ch, best_loss_q);
                }
                if (better) {
                    best_loss_ch = ch;
                    best_loss_q = q_root;
                }
            }
        }

        MCTSNode* best_winning_unproven_ch = nullptr;
        double best_winning_unproven_q = -1.0;
        if (best_unproven_ch) {
            const int min_credible_visits = std::max(16, best_unproven_ch->visits / 4);
            for (const auto& ch_ptr : root->children) {
                MCTSNode* ch = ch_ptr.get();
                if (ch->proven_state != ProvenState::UNPROVEN || ch->visits <= 0) continue;
                if (ch != best_unproven_ch && ch->visits < min_credible_visits) continue;
                double q_root = 1.0 - ch->value_sum / ch->visits;
                if (q_root > draw_root_q) {
                    if (is_better_std(ch, q_root, best_winning_unproven_ch, best_winning_unproven_q)) {
                        best_winning_unproven_ch = ch;
                        best_winning_unproven_q = q_root;
                    }
                }
            }
        }

        if (best_win_ch) {
            res.best_move = best_win_ch->move;
            res.win_prob = 1.0f;
            int plies = static_cast<int>(best_win_ch->mate_plies) + 1;
            res.mate_score = (plies + 1) / 2;
        } else if (best_draw_ch) {
            if (best_winning_unproven_ch) {
                res.best_move = best_winning_unproven_ch->move;
                res.win_prob = static_cast<float>(best_winning_unproven_q);
            } else if (best_unproven_ch && best_unproven_ch->visits > best_draw_ch->visits &&
                       best_unproven_q >= draw_bailout_q) {
                res.best_move = best_unproven_ch->move;
                res.win_prob = static_cast<float>(best_unproven_q);
            } else {
                res.best_move = best_draw_ch->move;
                res.win_prob = 0.5f;
            }
        } else if (best_unproven_ch) {
            res.best_move = best_unproven_ch->move;
            res.win_prob = (best_unproven_ch->visits > 0) ? static_cast<float>(best_unproven_q) : 0.5f;
        } else if (root->next_unvis_idx < root->legal_moves.size()) {
            res.best_move = root->legal_moves[root->next_unvis_idx];
            res.win_prob = (root->visits > 0) ? static_cast<float>(root->value_sum / root->visits) : 0.5f;
        } else if (best_loss_ch) {
            res.best_move = best_loss_ch->move;
            res.win_prob = 0.0f;
            int plies = static_cast<int>(best_loss_ch->mate_plies) + 1;
            res.mate_score = -((plies + 1) / 2);
        } else if (!root->legal_moves.empty()) {
            res.best_move = root->legal_moves[0];
            res.win_prob = (root->visits > 0) ? static_cast<float>(root->value_sum / root->visits) : 0.5f;
        }
        res.win_prob = std::clamp(res.win_prob, 0.0f, 1.0f);
        res.total_sims = std::max(1, std::max(sims_launched, res.total_evals));
        res.max_depth = std::max(1, max_seldepth);
        res.early_stopped = early_stop_triggered;

        save_root_state(std::move(root), board, base_zhash, game_moves, game_hash_counts, res.best_move);
        res.elapsed_ms = elapsed_since_ms(t0);
        return res;
    }

    OnnxGpuBackend& raw_backend() noexcept { return backend_; }

private:
    static double elapsed_since_ms(std::chrono::steady_clock::time_point t0) noexcept {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    [[nodiscard]] float blend_material(const chess::Board& b, float neural_wp) const noexcept {
        if (mat_weight_ == 0.0f) return neural_wp;
        return (1.0f - mat_weight_) * neural_wp + mat_weight_ * b.material_wp();
    }

    [[nodiscard]] float draw_value_for_side(chess::Color side_to_move, chess::Color root_color) const noexcept {
        if (contempt_ == 0.0f) return 0.5f;
        float v = (side_to_move == root_color) ? (0.5f - contempt_) : (0.5f + contempt_);
        return std::clamp(v, 0.01f, 0.99f);
    }

    static bool has_mate_in_one(chess::Board& b, const chess::MoveList& legal) noexcept {
        chess::UndoInfo u;
        for (chess::Move mv : legal) {
            b.make_move(mv, u);
            bool mate = b.is_checkmate();
            b.unmake_move(mv, u);
            if (mate) return true;
        }
        return false;
    }

    static void try_prove_node(MCTSNode* nd) noexcept {
        if (!nd->is_expanded || nd->legal_moves.empty()) return;
        if (nd->proven_state == ProvenState::PROVEN_LOSS || nd->proven_state == ProvenState::PROVEN_DRAW) {
            return;
        }

        // 1. Basta un solo figlio PROVEN_LOSS (avversario sconfitto) per dimostrare PROVEN_WIN,
        //    scegliendo la distanza al matto più breve.
        bool has_win = false;
        uint16_t min_win_plies = UINT16_MAX;
        for (const auto& ch : nd->children) {
            if (ch->proven_state == ProvenState::PROVEN_LOSS) {
                has_win = true;
                uint16_t cand = static_cast<uint16_t>(std::min<uint32_t>(UINT16_MAX - 1, ch->mate_plies + 1));
                if (cand < min_win_plies) min_win_plies = cand;
            }
        }
        if (has_win) {
            nd->proven_state = ProvenState::PROVEN_WIN;
            nd->mate_plies = min_win_plies;
            nd->proven_by_rep = false;
            return;
        }
        if (nd->proven_state == ProvenState::PROVEN_WIN) {
            return;
        }

        // 2. Per PROVEN_LOSS o PROVEN_DRAW tutti i figli legali devono essere istanziati e risolti.
        if (nd->children.size() < nd->legal_moves.size()) {
            return;
        }

        bool any_draw = false;
        bool any_rep = false;
        uint16_t max_loss_plies = 0;
        for (const auto& ch : nd->children) {
            if (ch->proven_state == ProvenState::UNPROVEN) {
                return;
            }
            if (ch->proven_state == ProvenState::PROVEN_DRAW) {
                any_draw = true;
                if (ch->proven_by_rep) any_rep = true;
            } else if (ch->proven_state == ProvenState::PROVEN_WIN) {
                uint16_t cand = static_cast<uint16_t>(std::min<uint32_t>(UINT16_MAX - 1, ch->mate_plies + 1));
                if (cand > max_loss_plies) max_loss_plies = cand;
                if (ch->proven_by_rep) any_rep = true;
            }
        }

        if (any_draw) {
            nd->proven_state = ProvenState::PROVEN_DRAW;
            nd->mate_plies = 0;
            nd->proven_by_rep = any_rep;
        } else {
            nd->proven_state = ProvenState::PROVEN_LOSS;
            nd->mate_plies = max_loss_plies;
            nd->proven_by_rep = any_rep;
        }
    }

    static void expand_node(
        MCTSNode* node,
        const std::vector<chess::Move>& sorted_moves,
        const std::vector<float>& sorted_priors
    ) {
        node->legal_moves = sorted_moves;
        node->priors = sorted_priors;
        node->next_unvis_idx = 0;
        node->is_expanded = true;
    }

    void backprop(const std::vector<MCTSNode*>& path, float leaf_value, chess::Color root_color) const noexcept {
        double v = static_cast<double>(leaf_value);
        const int n = static_cast<int>(path.size());
        for (int i = n - 1; i >= 0; --i) {
            MCTSNode* nd = path[i];
            nd->virtual_loss = std::max(0, nd->virtual_loss - 1);

            if (i < n - 1) {
                try_prove_node(nd);
            }

            if (nd->proven_state == ProvenState::PROVEN_WIN) {
                v = 1.0;
            } else if (nd->proven_state == ProvenState::PROVEN_LOSS) {
                v = 0.0;
            } else if (nd->proven_state == ProvenState::PROVEN_DRAW) {
                chess::Color nd_side = ((i & 1) == 0) ? root_color : ~root_color;
                v = static_cast<double>(draw_value_for_side(nd_side, root_color));
            }

            nd->visits += 1;
            nd->value_sum += v;
            v = 1.0 - v;
        }
    }

    static void cancel_virtual_loss(const std::vector<MCTSNode*>& path) noexcept {
        for (MCTSNode* nd : path) {
            nd->virtual_loss = std::max(0, nd->virtual_loss - 1);
        }
    }

    [[nodiscard]] double compute_dynamic_cpuct(double parent_n) const noexcept {
        const double n = std::max(0.0, parent_n);
        const double cb = static_cast<double>(c_puct_base_);
        return static_cast<double>(c_puct_init_) +
               static_cast<double>(c_puct_factor_) * std::log((n + cb + 1.0) / cb);
    }

    [[nodiscard]] bool can_early_stop(
        const MCTSNode* root,
        int sims_done,
        int max_sims,
        int target_nodes
    ) const noexcept {
        if (!early_stop_ || target_nodes <= 0 || max_sims <= 0) return false;
        if (static_cast<double>(sims_done) < 0.50 * static_cast<double>(max_sims)) return false;

        const int remaining_nodes = std::max(0, max_sims - sims_done);
        if (root->legal_moves.size() <= 1) return true;

        const MCTSNode* ch1 = nullptr;
        const MCTSNode* ch2 = nullptr;
        bool has_proven_draw = false;

        for (const auto& ch_ptr : root->children) {
            const MCTSNode* ch = ch_ptr.get();
            if (ch->proven_state == ProvenState::PROVEN_DRAW) {
                has_proven_draw = true;
            }
            if (!ch1 || ch->visits > ch1->visits ||
                (ch->visits == ch1->visits && ch->prior > ch1->prior)) {
                ch2 = ch1;
                ch1 = ch;
            } else if (!ch2 || ch->visits > ch2->visits ||
                       (ch->visits == ch2->visits && ch->prior > ch2->prior)) {
                ch2 = ch;
            }
        }

        if (!ch1 || ch1->visits <= 0) return false;
        if (ch1->proven_state == ProvenState::PROVEN_WIN || ch1->proven_state == ProvenState::PROVEN_DRAW) {
            return false;
        }

        const int n1 = ch1->visits;
        const int n2 = (ch2 != nullptr) ? ch2->visits : 0;
        if (n1 <= n2 + remaining_nodes) return false;

        const double q1 = (ch1->proven_state == ProvenState::PROVEN_LOSS)
                              ? 1.0
                              : (1.0 - ch1->value_sum / static_cast<double>(ch1->visits));
        if (has_proven_draw) {
            const double draw_q = static_cast<double>(std::clamp(0.5f - contempt_, 0.01f, 0.99f));
            if (q1 <= draw_q) return false;
        }

        double q2 = 0.0;
        if (ch2 != nullptr && ch2->visits > 0) {
            if (ch2->proven_state == ProvenState::PROVEN_LOSS) {
                q2 = 1.0;
            } else if (ch2->proven_state == ProvenState::PROVEN_WIN) {
                q2 = 0.0;
            } else if (ch2->proven_state == ProvenState::PROVEN_DRAW) {
                q2 = static_cast<double>(std::clamp(0.5f - contempt_, 0.01f, 0.99f));
            } else {
                q2 = 1.0 - ch2->value_sum / static_cast<double>(ch2->visits);
            }
        }

        const bool q_clear = (q1 >= q2 + 0.015);
        const bool dom_visits = (static_cast<double>(n1) >= 0.80 * static_cast<double>(sims_done));
        return q_clear || dom_visits;
    }

    MCTSNode* select_child(MCTSNode* node, double node_draw_q, bool is_root = false) {
        const double tot_n = std::max(0.0, static_cast<double>(node->visits + node->virtual_loss) - 1.0);
        const double cpuct = compute_dynamic_cpuct(tot_n);
        const double c_puct_sqrt = cpuct * std::sqrt(tot_n > 1.0 ? tot_n : 1.0);

        double visited_prior_sum = 0.0;
        MCTSNode* best_ch = nullptr;
        double best_score = -1e18;
        MCTSNode* extra_unvis_ch = nullptr;
        float extra_unvis_prior = -1.0f;

        for (auto& ch_ptr : node->children) {
            MCTSNode* ch = ch_ptr.get();
            double eff_n = static_cast<double>(ch->visits + ch->virtual_loss);
            float pr = ch->prior;
            if (ch->proven_state == ProvenState::PROVEN_LOSS) {
                visited_prior_sum += static_cast<double>(pr);
                double score = 1000.0 - static_cast<double>(ch->mate_plies);
                if (score > best_score) {
                    best_score = score;
                    best_ch = ch;
                }
            } else if (ch->proven_state == ProvenState::PROVEN_WIN) {
                visited_prior_sum += static_cast<double>(pr);
                double score = -1000.0 + static_cast<double>(ch->mate_plies) * 0.01;
                if (score > best_score) {
                    best_score = score;
                    best_ch = ch;
                }
            } else if (ch->proven_state == ProvenState::PROVEN_DRAW) {
                visited_prior_sum += static_cast<double>(pr);
                // Alla radice un figlio già risolto come PROVEN_DRAW non ha bisogno di ulteriori visite
                // finché esistono rami UNPROVEN o mosse inesplorate su cui investire il budget MCTS.
                double score = is_root
                                   ? (-500.0 + node_draw_q)
                                   : (node_draw_q / (1.0 + static_cast<double>(ch->virtual_loss)));
                if (score > best_score) {
                    best_score = score;
                    best_ch = ch;
                }
            } else if (eff_n > 0.0) {
                visited_prior_sum += static_cast<double>(pr);
                double score = (static_cast<double>(ch->visits) - ch->value_sum) / eff_n +
                               c_puct_sqrt * static_cast<double>(pr) / (1.0 + eff_n);
                if (score > best_score) {
                    best_score = score;
                    best_ch = ch;
                }
            } else if (pr > extra_unvis_prior) {
                extra_unvis_prior = pr;
                extra_unvis_ch = ch;
            }
        }

        uint16_t unvis_idx = node->next_unvis_idx;
        bool has_next_unvis = unvis_idx < node->priors.size();
        float cand_unvis_prior = has_next_unvis ? node->priors[unvis_idx] : -1.0f;
        bool use_extra = (extra_unvis_ch != nullptr) && (extra_unvis_prior >= cand_unvis_prior);
        float best_unvis_prior = use_extra ? extra_unvis_prior : cand_unvis_prior;

        if (best_unvis_prior >= 0.0f) {
            if (visited_prior_sum > 1.0) visited_prior_sum = 1.0;
            double parent_q = (node->visits > 0) ? (node->value_sum / static_cast<double>(node->visits)) : 0.5;
            double fpu_val = parent_q - static_cast<double>(fpu_reduction_) * std::sqrt(visited_prior_sum);
            if (fpu_val < 0.0) fpu_val = 0.0;
            double unvis_score = fpu_val + c_puct_sqrt * static_cast<double>(best_unvis_prior);
            if (unvis_score > best_score) {
                if (use_extra) return extra_unvis_ch;
                chess::Move mv = node->legal_moves[unvis_idx];
                auto new_ch = std::make_unique<MCTSNode>(mv, cand_unvis_prior);
                MCTSNode* ptr = new_ch.get();
                node->children.push_back(std::move(new_ch));
                node->next_unvis_idx = static_cast<uint16_t>(unvis_idx + 1);
                return ptr;
            }
        }

        return best_ch;
    }

    static std::unique_ptr<MCTSNode> sanitize_subtree(std::unique_ptr<MCTSNode> root) {
        root->move = chess::Move{};
        root->virtual_loss = 0;
        root->in_flight_slot = -1;
        if (!root->is_expanded) {
            root->proven_state = ProvenState::UNPROVEN;
            root->mate_plies = 0;
            root->proven_by_rep = false;
        }

        std::vector<MCTSNode*> order;
        order.reserve(256);
        order.push_back(root.get());
        bool any_rep_proven = false;

        for (size_t i = 0; i < order.size(); ++i) {
            MCTSNode* nd = order[i];
            nd->virtual_loss = 0;
            nd->in_flight_slot = -1;
            if (nd->proven_by_rep) any_rep_proven = true;
            for (auto& ch : nd->children) {
                if (ch) order.push_back(ch.get());
            }
        }

        if (any_rep_proven) {
            for (auto it = order.rbegin(); it != order.rend(); ++it) {
                MCTSNode* nd = *it;
                if (!nd->is_expanded) {
                    if (nd->proven_by_rep) {
                        nd->proven_state = ProvenState::UNPROVEN;
                        nd->mate_plies = 0;
                        nd->proven_by_rep = false;
                    }
                } else {
                    nd->proven_state = ProvenState::UNPROVEN;
                    nd->mate_plies = 0;
                    nd->proven_by_rep = false;
                    try_prove_node(nd);
                }
            }
        } else if (root->is_expanded) {
            try_prove_node(root.get());
        }
        return root;
    }

    std::unique_ptr<MCTSNode> obtain_root(
        const chess::Board& board,
        uint64_t base_zhash,
        const std::vector<chess::Move>& curr_moves,
        const std::unordered_map<uint64_t, int>& game_hash_counts
    ) {
        if (!saved_root_ || !has_saved_board_ || base_zhash != saved_base_zhash_) {
            saved_root_.reset();
            return std::make_unique<MCTSNode>();
        }

        // Protezione anti-ripetizione e anti-corruzione Q-value:
        // 1) Se halfmove_clock >= 90 i vincoli di patta 50 mosse sono imminenti.
        // 2) Se il colore alla radice è cambiato e Contempt != 0, i valori di patta (0.5 +- contempt) avrebbero segno invertito.
        // 3) Se una posizione è già comparsa >= 2 volte nella storia corrente, scarta l'albero per ricalcolare senza inerzia.
        if (board.halfmove_clock >= 90) {
            saved_root_.reset();
            return std::make_unique<MCTSNode>();
        }
        if (board.side != saved_board_.side && std::abs(contempt_) > 1e-6f) {
            saved_root_.reset();
            return std::make_unique<MCTSNode>();
        }
        for (const auto& [zh, cnt] : game_hash_counts) {
            if (cnt >= 2) {
                saved_root_.reset();
                return std::make_unique<MCTSNode>();
            }
        }

        const size_t n_prev = saved_move_history_.size();
        if (curr_moves.size() >= n_prev &&
            std::equal(saved_move_history_.begin(), saved_move_history_.end(), curr_moves.begin())) {
            if (curr_moves.size() == n_prev) {
                if (saved_board_.same_position(board) && saved_hash_counts_ == game_hash_counts) {
                    return sanitize_subtree(std::move(saved_root_));
                }
                saved_root_.reset();
                return std::make_unique<MCTSNode>();
            }

            chess::Board tb = saved_board_;
            chess::UndoInfo u;
            std::unordered_map<uint64_t, int> expected_counts = saved_hash_counts_;
            std::unique_ptr<MCTSNode> cur = std::move(saved_root_);
            bool intermediate_rep = false;

            for (size_t i = n_prev; i < curr_moves.size(); ++i) {
                if (!cur) break;
                chess::Move mv = curr_moves[i];
                const uint8_t prev_cr = tb.cr;
                tb.make_move(mv, u);
                if (tb.halfmove_clock == 0 || tb.cr != prev_cr) {
                    expected_counts.clear();
                }
                int new_cnt = (expected_counts[tb.zhash] += 1);
                if (new_cnt >= 2) {
                    // Un semiturno intermedio ha toccato una ripetizione (anche se seguito da cattura):
                    // quel nodo nell'albero precedente era valutato come foglia di patta 2-fold!
                    intermediate_rep = true;
                    cur.reset();
                    break;
                }
                cur = cur->detach_child(mv);
            }

            if (!intermediate_rep && cur && tb.same_position(board) && expected_counts == game_hash_counts) {
                return sanitize_subtree(std::move(cur));
            }
        }

        saved_root_.reset();
        return std::make_unique<MCTSNode>();
    }

    void save_root_state(
        std::unique_ptr<MCTSNode> root,
        const chess::Board& board,
        uint64_t base_zhash,
        const std::vector<chess::Move>& moves,
        const std::unordered_map<uint64_t, int>& hash_counts,
        chess::Move chosen_move
    ) {
        saved_root_ = std::move(root);
        saved_board_ = board;
        has_saved_board_ = true;
        saved_base_zhash_ = base_zhash;
        saved_move_history_ = moves;
        saved_hash_counts_ = hash_counts;
        last_chosen_move_ = chosen_move;
    }

    void submit_slot(int s) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            slots_[s].state = SlotState::QUEUED;
            req_queue_.push_back(s);
        }
        cv_req_.notify_one();
    }

    void wait_slot(int s) {
        std::unique_lock<std::mutex> lk(mtx_);
        if (slots_[s].state == SlotState::IDLE) return;
        cv_done_.wait(lk, [&]() { return slots_[s].state == SlotState::DONE || shutdown_; });
        slots_[s].state = SlotState::IDLE;
    }

    void gpu_worker_loop() {
        while (true) {
            int s = -1;
            int run_bs = 0;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_req_.wait(lk, [&]() { return shutdown_ || !req_queue_.empty(); });
                if (shutdown_ && req_queue_.empty()) return;
                s = req_queue_.front();
                req_queue_.erase(req_queue_.begin());
                slots_[s].state = SlotState::RUNNING;
                run_bs = slots_[s].padded_bs;
            }

            backend_.eval_raw(
                slots_[s].tokens.data(),
                run_bs,
                slots_[s].policy.data(),
                slots_[s].wp.data()
            );

            {
                std::lock_guard<std::mutex> lk(mtx_);
                slots_[s].state = SlotState::DONE;
            }
            cv_done_.notify_all();
        }
    }

    OnnxGpuBackend backend_;
    TranspositionTable tt_;

    std::string model_path_str_ = "runs/minichess_22m_r8_final/model_fp16.onnx";
    float mat_weight_ = 0.05f;
    float contempt_ = 0.05f;
    int batch_size_ = 32;
    bool double_buffer_ = false;
    float c_puct_init_ = 1.75f;
    float c_puct_factor_ = 2.50f;
    float c_puct_base_ = 19652.0f;
    float fpu_reduction_ = 0.20f;
    bool early_stop_ = true;
    bool prefer_trt_ = false;
    bool force_reload_ = false;

    std::unique_ptr<MCTSNode> saved_root_;
    chess::Board saved_board_;
    bool has_saved_board_ = false;
    uint64_t saved_base_zhash_ = 0;
    std::vector<chess::Move> saved_move_history_;
    std::unordered_map<uint64_t, int> saved_hash_counts_;
    chess::Move last_chosen_move_{};

    std::array<DoubleBufferSlot, 2> slots_{};
    std::vector<int> req_queue_;
    std::mutex mtx_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    std::thread worker_;
    bool shutdown_ = false;
};

// =============================================================================
// 6. PROTOCOLLO UCI COMPLETO + UTILITY CLI
// =============================================================================
std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_str(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

int winprob_to_cp(float wp) noexcept {
    double p = std::clamp(static_cast<double>(wp), 0.0005, 0.9995);
    double cp = std::log(p / (1.0 - p)) / 0.00368208;
    return static_cast<int>(std::lround(std::clamp(cp, -4000.0, 4000.0)));
}

struct PositionState {
    chess::Board board{};
    uint64_t base_zhash = 0;
    std::vector<chess::Move> moves;
    std::vector<uint64_t> hash_timeline;
    size_t irrev_idx = 0;

    PositionState() { set_startpos(); }

    void set_startpos() {
        board.set_fen(chess::Board::STARTPOS_FEN);
        base_zhash = board.zhash;
        moves.clear();
        hash_timeline = {board.zhash};
        irrev_idx = 0;
    }

    void set_fen(std::string_view fen) {
        board.set_fen(fen);
        base_zhash = board.zhash;
        moves.clear();
        hash_timeline = {board.zhash};
        irrev_idx = 0;
    }

    bool push_move(chess::Move mv) {
        if (mv.is_null()) return false;
        const chess::PieceType moved_pt = board.piece_on[mv.from()];
        const uint8_t prev_cr = board.cr;
        chess::UndoInfo u;
        board.make_move(mv, u);
        moves.push_back(mv);
        hash_timeline.push_back(board.zhash);
        if (moved_pt == chess::PAWN || u.captured != chess::NO_PIECE || board.cr != prev_cr || board.halfmove_clock == 0) {
            irrev_idx = hash_timeline.size() - 1;
        }
        return true;
    }

    void push_uci_move(std::string_view uci_mv) {
        std::string clean = to_lower_ascii(trim_str(std::string(uci_mv)));
        chess::Move mv = board.parse_uci_move(clean);
        (void)push_move(mv);
    }

    // Se un client UCI invia `position fen <fen>` senza `moves ...` mossa dopo mossa nella stessa partita,
    // ricostruisce la transizione di 1 o 2 semimosse preservando l'intera timeline Zobrist dall'inizio.
    void set_fen_or_advance(std::string_view fen, chess::Move hint_first_move = chess::Move{}) {
        chess::Board target;
        if (!target.set_fen(fen)) return;

        chess::Board start_b;
        if (target.same_position(start_b) && !board.same_position(start_b)) {
            set_fen(fen);
            return;
        }
        if (target.same_position(board) && target.halfmove_clock == board.halfmove_clock) {
            return;
        }

        chess::MoveList l1;
        board.generate_legal_moves(l1);
        chess::Board tb = board;
        chess::UndoInfo u1, u2;

        // 1) Verifica avanzamento di 1 semimossa
        for (chess::Move m1 : l1) {
            tb.make_move(m1, u1);
            if (tb.same_position(target) && tb.halfmove_clock == target.halfmove_clock) {
                push_move(m1);
                return;
            }
            tb.unmake_move(m1, u1);
        }

        // 2) Verifica avanzamento di 2 semimosse (prova per prima l'ultima mossa scelta dal motore)
        auto try_two_ply_from = [&](chess::Move m1) -> bool {
            tb.make_move(m1, u1);
            chess::MoveList l2;
            tb.generate_legal_moves(l2);
            for (chess::Move m2 : l2) {
                tb.make_move(m2, u2);
                if (tb.same_position(target) && tb.halfmove_clock == target.halfmove_clock) {
                    push_move(m1);
                    push_move(m2);
                    return true;
                }
                tb.unmake_move(m2, u2);
            }
            tb.unmake_move(m1, u1);
            return false;
        };

        if (!hint_first_move.is_null()) {
            for (chess::Move m1 : l1) {
                if (m1 == hint_first_move) {
                    if (try_two_ply_from(m1)) return;
                    break;
                }
            }
        }
        for (chess::Move m1 : l1) {
            if (m1 == hint_first_move) continue;
            if (try_two_ply_from(m1)) return;
        }

        set_fen(fen);
    }

    // Conteggi Zobrist completi dall'ultima mossa irreversibile (pedone, cattura o cambio diritti arrocco)
    [[nodiscard]] std::unordered_map<uint64_t, int> build_game_hash_counts() const {
        std::unordered_map<uint64_t, int> counts;
        if (hash_timeline.empty()) return counts;
        const size_t last = hash_timeline.size() - 1;
        const size_t start_idx = std::min(irrev_idx, last);
        counts.reserve((last - start_idx) + 2);
        for (size_t i = start_idx; i <= last; ++i) {
            counts[hash_timeline[i]] += 1;
        }
        return counts;
    }
};

void run_uci_loop() {
    NativeMCTSEngine engine;
    PositionState pos;
    std::atomic<bool> stop_flag{false};

    std::string line;
    while (std::getline(std::cin, line)) {
        line = trim_str(line);
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        std::string cmd_l = to_lower_ascii(cmd);

        if (cmd_l == "uci") {
            std::cout << "id name MiniChess-22M Native C++20\n"
                      << "id author MiniChess Team\n"
                      << "option name ModelPath type string default runs/minichess_22m_r8_final/model_fp16.onnx\n"
                      << "option name MatWeight type string default 0.05\n"
                      << "option name Contempt type string default 0.05\n"
                      << "option name BatchSize type spin default 32 min 1 max 64\n"
                      << "option name DoubleBuffer type check default false\n"
                      << "option name CPuctInit type string default 1.75\n"
                      << "option name CPuctFactor type string default 2.50\n"
                      << "option name CPuctBase type string default 19652.0\n"
                      << "option name FPUReduction type string default 0.20\n"
                      << "option name EarlyStop type check default true\n"
                      << "option name ExecutionProvider type combo default CUDA var CUDA var TensorRT\n"
                      << "uciok\n"
                      << std::flush;
        } else if (cmd_l == "isready") {
            try {
                engine.ensure_ready();
                std::cout << "readyok\n" << std::flush;
            } catch (const std::exception& e) {
                std::cout << "info string ERROR loading ONNX model: " << e.what() << "\n"
                          << "readyok\n"
                          << std::flush;
            }
        } else if (cmd_l == "setoption") {
            // Formato: setoption name <Name> [value <Value>]
            std::string tok;
            std::string opt_name, opt_val;
            bool reading_name = false, reading_val = false;
            while (iss >> tok) {
                std::string tl = to_lower_ascii(tok);
                if (tl == "name" && !reading_val) {
                    reading_name = true;
                    continue;
                }
                if (tl == "value") {
                    reading_name = false;
                    reading_val = true;
                    continue;
                }
                if (reading_name) {
                    if (!opt_name.empty()) opt_name += " ";
                    opt_name += tok;
                } else if (reading_val) {
                    if (!opt_val.empty()) opt_val += " ";
                    opt_val += tok;
                }
            }

            std::string name_l = to_lower_ascii(trim_str(opt_name));
            opt_val = trim_str(opt_val);

            try {
                if (name_l == "modelpath") {
                    if (!opt_val.empty()) engine.set_model_path(opt_val);
                } else if (name_l == "matweight") {
                    engine.set_mat_weight(std::stof(opt_val));
                } else if (name_l == "contempt") {
                    engine.set_contempt(std::stof(opt_val));
                } else if (name_l == "batchsize") {
                    engine.set_batch_size(std::stoi(opt_val));
                } else if (name_l == "doublebuffer") {
                    std::string vl = to_lower_ascii(opt_val);
                    engine.set_double_buffer(vl == "true" || vl == "1" || vl == "on");
                } else if (name_l == "cpuctinit" || name_l == "cpuct") {
                    engine.set_c_puct_init(std::stof(opt_val));
                } else if (name_l == "cpuctfactor") {
                    engine.set_c_puct_factor(std::stof(opt_val));
                } else if (name_l == "cpuctbase") {
                    engine.set_c_puct_base(std::stof(opt_val));
                } else if (name_l == "fpureduction") {
                    engine.set_fpu_reduction(std::stof(opt_val));
                } else if (name_l == "earlystop") {
                    std::string vl = to_lower_ascii(opt_val);
                    engine.set_early_stop(vl == "true" || vl == "1" || vl == "on");
                } else if (name_l == "executionprovider") {
                    engine.set_prefer_trt(to_lower_ascii(opt_val) == "tensorrt");
                }
            } catch (const std::exception& e) {
                std::cout << "info string Invalid option value for " << opt_name << ": " << e.what() << "\n"
                          << std::flush;
            }
        } else if (cmd_l == "ucinewgame") {
            engine.reset_tree(true);
            pos.set_startpos();
        } else if (cmd_l == "position") {
            std::string sub;
            iss >> sub;
            std::string sub_l = to_lower_ascii(sub);
            if (sub_l == "startpos") {
                pos.set_startpos();
                std::string maybe_moves;
                if (iss >> maybe_moves && to_lower_ascii(maybe_moves) == "moves") {
                    std::string mv_s;
                    while (iss >> mv_s) pos.push_uci_move(mv_s);
                }
            } else if (sub_l == "fen") {
                std::string fen_str, tok;
                bool has_moves = false;
                while (iss >> tok) {
                    if (to_lower_ascii(tok) == "moves") {
                        has_moves = true;
                        break;
                    }
                    if (!fen_str.empty()) fen_str += " ";
                    fen_str += tok;
                }
                if (has_moves) {
                    pos.set_fen(fen_str);
                    std::string mv_s;
                    while (iss >> mv_s) pos.push_uci_move(mv_s);
                } else {
                    pos.set_fen_or_advance(fen_str, engine.last_chosen_move());
                }
            }
        } else if (cmd_l == "go") {
            int nodes = -1;
            int movetime = -1;
            int wtime = -1, btime = -1, winc = 0, binc = 0, movestogo = 30;
            bool infinite = false;

            std::string tok;
            while (iss >> tok) {
                std::string tl = to_lower_ascii(tok);
                if (tl == "nodes") iss >> nodes;
                else if (tl == "movetime") iss >> movetime;
                else if (tl == "wtime") iss >> wtime;
                else if (tl == "btime") iss >> btime;
                else if (tl == "winc") iss >> winc;
                else if (tl == "binc") iss >> binc;
                else if (tl == "movestogo") iss >> movestogo;
                else if (tl == "infinite") infinite = true;
            }

            if (nodes < 0 && movetime < 0 && !infinite) {
                int rem = (pos.board.side == chess::WHITE) ? wtime : btime;
                int inc = (pos.board.side == chess::WHITE) ? winc : binc;
                if (rem > 0) {
                    int mtg = std::max(10, movestogo);
                    movetime = std::max(10, std::min(rem / 2, rem / mtg + (inc * 3) / 4));
                } else {
                    nodes = 800;
                }
            }

            stop_flag.store(false, std::memory_order_relaxed);
            auto counts = pos.build_game_hash_counts();
            auto res = engine.search(pos.board, pos.base_zhash, pos.moves, counts, nodes, movetime, stop_flag);

            int ms_int = std::max(1, static_cast<int>(std::lround(res.elapsed_ms)));
            int64_t nps = static_cast<int64_t>(std::llround(
                static_cast<double>(res.total_sims) / std::max(1e-6, res.elapsed_ms / 1000.0)
            ));

            std::cout << "info depth " << std::max(1, res.max_depth / 2)
                      << " seldepth " << res.max_depth
                      << " nodes " << res.total_sims
                      << " nps " << nps
                      << " time " << ms_int;
            if (res.mate_score != 0) {
                std::cout << " score mate " << res.mate_score;
            } else {
                std::cout << " score cp " << winprob_to_cp(res.win_prob);
            }
            std::cout << " pv " << res.best_move.uci() << "\n"
                      << "bestmove " << res.best_move.uci() << "\n"
                      << std::flush;
        } else if (cmd_l == "stop") {
            stop_flag.store(true, std::memory_order_relaxed);
        } else if (cmd_l == "quit" || cmd_l == "exit") {
            break;
        }
    }
}

int run_dump_tokens(std::string_view fen) {
    chess::Board b;
    if (!b.set_fen(fen)) {
        std::cerr << "Invalid FEN: " << fen << "\n";
        return 1;
    }
    uint8_t tok[SEQ_LEN];
    b.encode_tokens(tok);
    for (int i = 0; i < SEQ_LEN; ++i) {
        if (i > 0) std::cout << ' ';
        std::cout << static_cast<int>(tok[i]);
    }
    std::cout << '\n';
    return 0;
}

int run_eval_raw_cli(const char* onnx_file, const char* in_bin, const char* out_p_bin, const char* out_v_bin) {
    std::ifstream fin(in_bin, std::ios::binary | std::ios::ate);
    if (!fin) {
        std::cerr << "Cannot open input binary: " << in_bin << "\n";
        return 1;
    }
    std::streamsize sz = fin.tellg();
    fin.seekg(0, std::ios::beg);
    if (sz <= 0 || (sz % (SEQ_LEN * static_cast<std::streamsize>(sizeof(int64_t)))) != 0) {
        std::cerr << "Invalid input binary size: " << sz << "\n";
        return 1;
    }
    int bsz = static_cast<int>(sz / (SEQ_LEN * static_cast<std::streamsize>(sizeof(int64_t))));
    std::vector<int64_t> tokens(static_cast<size_t>(bsz) * SEQ_LEN);
    fin.read(reinterpret_cast<char*>(tokens.data()), sz);

    OnnxGpuBackend backend;
    backend.load(fs::path(onnx_file), false);

    std::vector<float> out_p(static_cast<size_t>(bsz) * NUM_MOVES);
    std::vector<float> out_v(static_cast<size_t>(bsz));
    backend.eval_raw(tokens.data(), bsz, out_p.data(), out_v.data());

    std::ofstream fp(out_p_bin, std::ios::binary);
    std::ofstream fv(out_v_bin, std::ios::binary);
    fp.write(reinterpret_cast<const char*>(out_p.data()), static_cast<std::streamsize>(out_p.size() * sizeof(float)));
    fv.write(reinterpret_cast<const char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * sizeof(float)));
    return 0;
}

int run_perft_suite() {
    struct PerftCase {
        const char* name;
        const char* fen;
        int depth;
        uint64_t expected;
    };
    static constexpr PerftCase cases[] = {
        {"Startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609ULL},
        {"Kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603ULL},
        {"EP-Pin Pos3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624ULL},
        {"Promotions Pos4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333ULL},
        {"Talkchess Pos5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487ULL},
    };

    auto t0 = std::chrono::steady_clock::now();
    uint64_t total_nodes = 0;
    for (const auto& c : cases) {
        chess::Board b(c.fen);
        uint64_t got = chess::perft(b, c.depth);
        total_nodes += got;
        bool ok = (got == c.expected) && (b.zhash == b.compute_zhash());
        std::cout << "[PERFT] " << std::left << std::setw(18) << c.name
                  << " d=" << c.depth << " -> " << got
                  << (ok ? " [OK]\n" : " [FAIL]\n");
        if (!ok) return 1;
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[PERFT ALL PASS] " << total_nodes << " nodi in " << std::fixed << std::setprecision(3)
              << dt << "s (" << static_cast<uint64_t>(total_nodes / std::max(1e-6, dt)) << " nps)\n";
    return 0;
}

int run_micro_bench(int sims, int batch_size, const std::string& model_override, bool double_buf = false) {
    NativeMCTSEngine engine;
    if (!model_override.empty()) engine.set_model_path(model_override);
    engine.set_batch_size(batch_size);
    engine.set_double_buffer(double_buf);
    engine.set_early_stop(false);
    engine.ensure_ready();

    // Posizione di mediogioco tattico ricco (Siciliana Aperta) per misurare NPS reali senza scorciatoie banali
    const char* bench_fen = "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9";
    PositionState pos;
    pos.set_fen(bench_fen);

    std::atomic<bool> stop_flag{false};
    // 1 giro breve a freddo per stabilizzare frequenze clock GPU, poi reset completo di albero e TT
    {
        auto warm_counts = pos.build_game_hash_counts();
        (void)engine.search(pos.board, pos.base_zhash, pos.moves, warm_counts, 128, -1, stop_flag);
        engine.reset_tree(true);
    }

    auto counts = pos.build_game_hash_counts();
    auto res = engine.search(pos.board, pos.base_zhash, pos.moves, counts, sims, -1, stop_flag);
    double nps = static_cast<double>(res.total_sims) / std::max(1e-6, res.elapsed_ms / 1000.0);
    double eval_s = static_cast<double>(res.total_evals) / std::max(1e-6, res.elapsed_ms / 1000.0);

    std::cout << "========================================================================\n"
              << "[BENCH NATIVE C++20] EP=" << engine.active_ep()
              << " | BatchSize=" << batch_size
              << " | DoubleBuf=" << (engine.double_buffer() ? "ON" : "OFF")
              << " | TargetSims=" << sims << "\n"
              << "  FEN      : " << bench_fen << "\n"
              << "  BestMove : " << res.best_move.uci()
              << " | WinProb=" << std::fixed << std::setprecision(4) << res.win_prob
              << " (" << winprob_to_cp(res.win_prob) << " cp)\n"
              << "  Elapsed  : " << std::fixed << std::setprecision(2) << res.elapsed_ms << " ms\n"
              << "  Sims     : " << res.total_sims << " (GPU Evals: " << res.total_evals
              << ", SelDepth: " << res.max_depth << ")\n"
              << "  Speed    : " << std::fixed << std::setprecision(0) << nps << " NPS"
              << " (" << eval_s << " GPU evals/s)\n"
              << "========================================================================\n"
              << std::flush;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    if (argc >= 3 && std::string_view(argv[1]) == "--dump-tokens") {
        return run_dump_tokens(argv[2]);
    }

    if (argc >= 2 && std::string_view(argv[1]) == "--perft") {
        return run_perft_suite();
    }

    configure_dll_search_paths();

    try {
        if (argc >= 6 && std::string_view(argv[1]) == "--eval-raw") {
            return run_eval_raw_cli(argv[2], argv[3], argv[4], argv[5]);
        }

        if (argc >= 2 && std::string_view(argv[1]) == "--bench") {
            int sims = (argc >= 3) ? std::atoi(argv[2]) : 2400;
            int bs = (argc >= 4) ? std::atoi(argv[3]) : 32;
            std::string mp = (argc >= 5 && std::string_view(argv[4]) != "-") ? argv[4] : "";
            bool db = (argc >= 6) ? (std::atoi(argv[5]) != 0) : false;
            return run_micro_bench(sims, bs, mp, db);
        }

        run_uci_loop();
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] " << e.what() << "\n";
        return 1;
    }
    return 0;
}
