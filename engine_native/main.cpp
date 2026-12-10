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
#include <exception>
#include <filesystem>
#include <functional>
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
#include "third_party/fathom/tbprobe.h"

namespace fs = std::filesystem;

namespace {

constexpr int SEQ_LEN = 69;
constexpr int NUM_MOVES = 1968;
constexpr int MAX_BATCH = 64;
constexpr size_t TT_NUM_BUCKETS = 16384;  // 16384 * 4-way = 65536 posizioni in Zobrist TT
constexpr uint16_t TB_PROVEN_PLY_BASE = 200;  // Distingue WDL Syzygy da matti esatti (0..199 plies)
constexpr int TB_CP_WIN_BASE = 20000;         // Score UCI standard per vittorie/sconfitte Syzygy DTZ

// =============================================================================
// 1. RISOLUZIONE AUTOMATICA DLL CUDA 13 / cuDNN 9 / ONNX RUNTIME SU WINDOWS
// =============================================================================
fs::path get_executable_dir() {
    wchar_t buf[4096];
    DWORD len = GetModuleFileNameW(nullptr, buf, 4096);
    if (len == 0 || len >= 4096) return fs::current_path();
    return fs::path(buf).parent_path();
}

void prepend_dll_directories(const std::vector<fs::path>& dirs) {
    if (dirs.empty()) return;
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    std::wstring prepend_path;
    for (const auto& d : dirs) {
        std::error_code ec;
        fs::path abs_d = fs::weakly_canonical(d, ec);
        std::wstring ws = (ec ? d : abs_d).wstring();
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

void ensure_tensorrt_dll_search_paths() {
    static std::once_flag trt_dll_once;
    std::call_once(trt_dll_once, []() {
        fs::path exe_dir = get_executable_dir();
        fs::path repo_root = exe_dir.parent_path();
        std::vector<fs::path> trt_dirs;

        fs::path venv_trt = repo_root / ".venv" / "Lib" / "site-packages" / "tensorrt_libs";
        if (fs::is_directory(venv_trt)) {
            trt_dirs.push_back(venv_trt);
        } else {
            fs::path cwd_trt = fs::current_path() / ".venv" / "Lib" / "site-packages" / "tensorrt_libs";
            if (fs::is_directory(cwd_trt)) trt_dirs.push_back(cwd_trt);
        }

        wchar_t trt_env[2048];
        if (GetEnvironmentVariableW(L"TENSORRT_DIR", trt_env, 2048) > 0) {
            fs::path trt_lib = fs::path(trt_env) / "lib";
            if (fs::is_directory(trt_lib)) trt_dirs.push_back(trt_lib);
            fs::path trt_bin = fs::path(trt_env) / "bin";
            if (fs::is_directory(trt_bin)) trt_dirs.push_back(trt_bin);
        }
        if (fs::is_directory("C:/TensorRT/lib")) {
            trt_dirs.emplace_back("C:/TensorRT/lib");
        }

        prepend_dll_directories(trt_dirs);
    });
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

    prepend_dll_directories(extra_dirs);
}

// =============================================================================
// 1b. SYZYGY TABLEBASES (FATHOM): INIT UNICO + MAPPING BITBOARD / EP / MOSSE
// =============================================================================
class SyzygyManager {
public:
    static SyzygyManager& instance() {
        static SyzygyManager inst;
        return inst;
    }

    // Auto-rileva `syzygy_5` nella directory di lavoro (con fallback alla root repo)
    // ed esegue `tb_init` una sola volta se non ancora configurato.
    void ensure_initialized() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (initialized_) return;
        initialized_ = true;
        std::string detected = detect_default_path();
        if (!detected.empty()) {
            tb_init(detected.c_str());
            active_path_ = std::move(detected);
        }
    }

    // Aggiorna `SyzygyPath`: invoca `tb_init(path)` SOLO se il path effettivo cambia.
    // Restituisce true se le tablebase sono state ricaricate.
    bool set_path(const std::string& raw_val) {
        std::lock_guard<std::mutex> lk(mtx_);
        initialized_ = true;

        std::string clean = raw_val;
        while (!clean.empty() && std::isspace(static_cast<unsigned char>(clean.front()))) clean.erase(clean.begin());
        while (!clean.empty() && std::isspace(static_cast<unsigned char>(clean.back()))) clean.pop_back();

        std::string target;
        if (clean.empty() || clean == "<empty>" || clean == "<auto>") {
            target = detect_default_path();
        } else if (clean == "none" || clean == "off" || clean == "<none>") {
            target.clear();
        } else {
            target = normalize_multi_path(clean);
        }

        if (target == active_path_) {
            return false;
        }
        tb_init(target.c_str());
        active_path_ = std::move(target);
        return true;
    }

    [[nodiscard]] std::string active_path() {
        std::lock_guard<std::mutex> lk(mtx_);
        return active_path_;
    }

private:
    SyzygyManager() = default;

    static std::string detect_default_path() {
        std::error_code ec;
        fs::path cwd_tb = fs::current_path(ec) / "syzygy_5";
        if (!ec && fs::is_directory(cwd_tb, ec)) {
            fs::path canon = fs::weakly_canonical(cwd_tb, ec);
            return (ec ? cwd_tb : canon).string();
        }
        fs::path repo_tb = get_executable_dir().parent_path() / "syzygy_5";
        if (fs::is_directory(repo_tb, ec)) {
            fs::path canon = fs::weakly_canonical(repo_tb, ec);
            return (ec ? repo_tb : canon).string();
        }
        return {};
    }

    static std::string normalize_multi_path(const std::string& raw) {
        std::string out;
        size_t start = 0;
        while (start <= raw.size()) {
            size_t sep = raw.find(';', start);
            std::string part = (sep == std::string::npos) ? raw.substr(start) : raw.substr(start, sep - start);
            while (!part.empty() && std::isspace(static_cast<unsigned char>(part.front()))) part.erase(part.begin());
            while (!part.empty() && std::isspace(static_cast<unsigned char>(part.back()))) part.pop_back();
            if (!part.empty()) {
                std::error_code ec;
                fs::path p(part);
                if (!fs::is_directory(p, ec)) {
                    fs::path repo_rel = get_executable_dir().parent_path() / p;
                    if (fs::is_directory(repo_rel, ec)) p = repo_rel;
                }
                fs::path canon = fs::weakly_canonical(p, ec);
                std::string s = (ec ? p : canon).string();
                if (!out.empty()) out.push_back(';');
                out += s;
            }
            if (sep == std::string::npos) break;
            start = sep + 1;
        }
        return out;
    }

    std::mutex mtx_;
    std::string active_path_;
    bool initialized_ = false;
};

// Mappatura esatta chess::Board <-> Fathom:
// - Case bitboard: entrambi usano A1=0 .. H1=7 .. A8=56 .. H8=63 (`1ULL << sq`).
// - Colore al tratto: in chess.hpp WHITE=0, BLACK=1; Fathom richiede `turn = true` per White, `false` per Black.
// - Casa en-passant: in chess.hpp `ep_sq == NO_SQ (64)` se assente e `[16..23]/[40..47]` solo se esiste
//   cattura e.p. strettamente legale; Fathom richiede `0` quando assente, altrimenti l'indice casa `0..63`.
inline unsigned fathom_ep_sq(const chess::Board& b) noexcept {
    return (b.ep_sq != chess::NO_SQ) ? static_cast<unsigned>(b.ep_sq) : 0u;
}

inline chess::PieceType fathom_promo_to_pt(unsigned tb_promo) noexcept {
    switch (tb_promo) {
        case TB_PROMOTES_QUEEN:  return chess::QUEEN;
        case TB_PROMOTES_ROOK:   return chess::ROOK;
        case TB_PROMOTES_BISHOP: return chess::BISHOP;
        case TB_PROMOTES_KNIGHT: return chess::KNIGHT;
        default:                 return chess::NO_PIECE;
    }
}

inline chess::Move match_fathom_move(const chess::MoveList& legal, unsigned tb_res) noexcept {
    const int from = static_cast<int>(TB_GET_FROM(tb_res));
    const int to = static_cast<int>(TB_GET_TO(tb_res));
    const chess::PieceType promo = fathom_promo_to_pt(TB_GET_PROMOTES(tb_res));
    for (chess::Move mv : legal) {
        if (mv.from() == from && mv.to() == to && mv.promotion() == promo) {
            return mv;
        }
    }
    return chess::Move{};
}

inline unsigned probe_syzygy_leaf_wdl(const chess::Board& b) noexcept {
    const unsigned max_pieces = TB_LARGEST;
    if (max_pieces == 0 || b.cr != 0 || b.halfmove_clock != 0) {
        return TB_RESULT_FAILED;
    }
    if (static_cast<unsigned>(std::popcount(b.occ())) > max_pieces) {
        return TB_RESULT_FAILED;
    }
    return tb_probe_wdl(
        b.color_bb[chess::WHITE],
        b.color_bb[chess::BLACK],
        b.piece_bb[chess::KING],
        b.piece_bb[chess::QUEEN],
        b.piece_bb[chess::ROOK],
        b.piece_bb[chess::BISHOP],
        b.piece_bb[chess::KNIGHT],
        b.piece_bb[chess::PAWN],
        0u,
        0u,
        fathom_ep_sq(b),
        b.side == chess::WHITE
    );
}

inline unsigned probe_syzygy_root_dtz(const chess::Board& b, unsigned* out_results) noexcept {
    const unsigned max_pieces = TB_LARGEST;
    if (max_pieces == 0 || b.cr != 0) {
        return TB_RESULT_FAILED;
    }
    if (static_cast<unsigned>(std::popcount(b.occ())) > max_pieces) {
        return TB_RESULT_FAILED;
    }
    return tb_probe_root(
        b.color_bb[chess::WHITE],
        b.color_bb[chess::BLACK],
        b.piece_bb[chess::KING],
        b.piece_bb[chess::QUEEN],
        b.piece_bb[chess::ROOK],
        b.piece_bb[chess::BISHOP],
        b.piece_bb[chess::KNIGHT],
        b.piece_bb[chess::PAWN],
        static_cast<unsigned>(b.halfmove_clock),
        0u,
        fathom_ep_sq(b),
        b.side == chess::WHITE,
        out_results
    );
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

    void load(const fs::path& model_path, bool prefer_trt = false, const fs::path& trt_cache_dir = {}) {
        if (!fs::is_regular_file(model_path)) {
            throw std::runtime_error("File modello ONNX non trovato: " + model_path.string());
        }

        clear_buckets();
        session_.reset();
        pinned_alloc_.reset();
        last_trt_error_.clear();
        trt_fallback_used_ = false;

        std::error_code ec;
        fs::path canon_model = fs::weakly_canonical(model_path, ec);
        if (ec) canon_model = model_path;
        fs::path eff_cache_dir = trt_cache_dir.empty() ? canon_model.parent_path() : trt_cache_dir;
        fs::path canon_cache = fs::weakly_canonical(eff_cache_dir, ec);
        if (!ec) eff_cache_dir = canon_cache;

        auto mark_loaded = [&]() {
            loaded_path_ = canon_model;
            loaded_prefer_trt_ = prefer_trt;
            loaded_cache_dir_ = eff_cache_dir;
        };

        if (prefer_trt) {
            ensure_tensorrt_dll_search_paths();
            if (!eff_cache_dir.empty()) {
                fs::create_directories(eff_cache_dir, ec);
            }
            // Tenta TensorRT EP V2 (prima con trt_cuda_graph_enable=1, poi senza)
            if (try_init_session(canon_model, eff_cache_dir, /*use_trt=*/true, /*use_cuda_graph=*/true)) {
                mark_loaded();
                return;
            }
            if (try_init_session(canon_model, eff_cache_dir, /*use_trt=*/true, /*use_cuda_graph=*/false)) {
                mark_loaded();
                return;
            }
            trt_fallback_used_ = true;
        }

        // 1) Tenta CUDA EP con CUDA Graphs + CudaPinned IoBinding (zero overhead lancio kernel WDDM)
        if (try_init_session(canon_model, eff_cache_dir, /*use_trt=*/false, /*use_cuda_graph=*/true)) {
            mark_loaded();
            return;
        }

        // 2) Fallback CUDA EP standard con CudaPinned IoBinding
        if (try_init_session(canon_model, eff_cache_dir, /*use_trt=*/false, /*use_cuda_graph=*/false)) {
            mark_loaded();
            return;
        }

        // 3) Fallback CPU EP
        Ort::SessionOptions cpu_opts;
        cpu_opts.SetIntraOpNumThreads(2);
        cpu_opts.SetInterOpNumThreads(1);
        cpu_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        std::wstring wpath = canon_model.wstring();
        session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), cpu_opts);
        active_ep_ = "CPU";
        cuda_graph_on_ = false;
        mark_loaded();
    }

    [[nodiscard]] bool is_loaded_for(const fs::path& p, bool prefer_trt, const fs::path& trt_cache_dir) const {
        if (!session_) return false;
        std::error_code ec;
        fs::path canon_p = fs::weakly_canonical(p, ec);
        if (ec) canon_p = p;
        fs::path eff_cache = trt_cache_dir.empty() ? canon_p.parent_path() : trt_cache_dir;
        fs::path canon_cache = fs::weakly_canonical(eff_cache, ec);
        if (!ec) eff_cache = canon_cache;
        return canon_p == loaded_path_ &&
               prefer_trt == loaded_prefer_trt_ &&
               (!prefer_trt || eff_cache == loaded_cache_dir_);
    }

    [[nodiscard]] const std::string& active_ep() const noexcept { return active_ep_; }
    [[nodiscard]] bool trt_fallback_used() const noexcept { return trt_fallback_used_; }
    [[nodiscard]] const std::string& last_trt_error() const noexcept { return last_trt_error_; }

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

    bool try_init_session(
        const fs::path& model_path,
        const fs::path& trt_cache_dir,
        bool use_trt,
        bool use_cuda_graph
    ) {
        try {
            clear_buckets();
            session_.reset();
            pinned_alloc_.reset();

            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(1);
            opts.SetInterOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            if (use_trt) {
                std::string cache_dir_utf8 = trt_cache_dir.string();
                Ort::TensorRTProviderOptions trt_opts;
                trt_opts.Update({
                    {"device_id", "0"},
                    {"trt_max_workspace_size", "2147483648"},
                    {"trt_fp16_enable", "1"},
                    {"trt_engine_cache_enable", "1"},
                    {"trt_engine_cache_path", cache_dir_utf8},
                    {"trt_timing_cache_enable", "1"},
                    {"trt_timing_cache_path", cache_dir_utf8},
                    {"trt_profile_min_shapes", "board_tokens:1x69"},
                    {"trt_profile_opt_shapes", "board_tokens:32x69"},
                    {"trt_profile_max_shapes", "board_tokens:64x69"},
                    {"trt_cuda_graph_enable", use_cuda_graph ? "1" : "0"}
                });
                opts.AppendExecutionProvider_TensorRT_V2(*trt_opts);

                // Fallback secondario CUDA EP per eventuali sotto-grafi non supportati da TRT
                Ort::CUDAProviderOptions cuda_fallback_opts;
                cuda_fallback_opts.Update({
                    {"device_id", "0"},
                    {"cudnn_conv_algo_search", "HEURISTIC"},
                    {"do_copy_in_default_stream", "1"},
                    {"enable_cuda_graph", "0"}
                });
                opts.AppendExecutionProvider_CUDA_V2(*cuda_fallback_opts);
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

            if (use_trt && GetModuleHandleW(L"onnxruntime_providers_tensorrt.dll") == nullptr) {
                throw std::runtime_error("onnxruntime_providers_tensorrt.dll non caricata nel processo");
            }

            cuda_graph_on_ = (!use_trt && use_cuda_graph);
            active_ep_ = use_trt
                             ? (use_cuda_graph ? "TensorRT+Graph" : "TensorRT")
                             : (use_cuda_graph ? "CUDA+Graph" : "CUDA");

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
        } catch (const std::exception& e) {
            if (use_trt && last_trt_error_.empty()) {
                last_trt_error_ = e.what();
                for (char& ch : last_trt_error_) {
                    if (ch == '\r' || ch == '\n') ch = ' ';
                }
                while (!last_trt_error_.empty() && last_trt_error_.back() == ' ') {
                    last_trt_error_.pop_back();
                }
            }
            clear_buckets();
            session_.reset();
            pinned_alloc_.reset();
            return false;
        } catch (...) {
            if (use_trt && last_trt_error_.empty()) {
                last_trt_error_ = "errore sconosciuto durante init TensorRT EP";
            }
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
    fs::path loaded_cache_dir_;
    bool loaded_prefer_trt_ = false;
    bool trt_fallback_used_ = false;
    std::string last_trt_error_;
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
        SyzygyManager::instance().ensure_initialized();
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
    void set_move_overhead_ms(int ms) noexcept { move_overhead_ms_ = std::clamp(ms, 0, 5000); }
    [[nodiscard]] int move_overhead_ms() const noexcept { return move_overhead_ms_; }

    void set_prefer_trt(bool trt) {
        if (trt != prefer_trt_) {
            prefer_trt_ = trt;
            force_reload_ = true;
        }
    }

    void set_trt_cache_dir(const std::string& dir) {
        std::string clean = dir;
        if (clean == "<empty>" || clean == "<auto>") clean.clear();
        if (clean != trt_cache_dir_str_) {
            trt_cache_dir_str_ = clean;
            if (prefer_trt_) force_reload_ = true;
        }
    }

    void set_syzygy_path(const std::string& path) {
        if (SyzygyManager::instance().set_path(path)) {
            reset_tree(true);
        }
    }

    fs::path resolve_model_path() const {
        auto try_resolve = [](const std::string& rel_or_abs) -> fs::path {
            fs::path p(rel_or_abs);
            if (fs::is_regular_file(p)) return p;
            fs::path repo_rel = get_executable_dir().parent_path() / p;
            if (fs::is_regular_file(repo_rel)) return repo_rel;
            return {};
        };
        if (fs::path r = try_resolve(model_path_str_); !r.empty()) return r;
        if (fs::path fb = try_resolve("runs/minichess_v2_2d_r1/model_fp16.onnx"); !fb.empty()) return fb;
        if (fs::path fb2 = try_resolve("runs/minichess_22m_r8_final/model_fp16.onnx"); !fb2.empty()) return fb2;
        return fs::path(model_path_str_);
    }

    fs::path resolve_trt_cache_dir(const fs::path& resolved_model) const {
        if (trt_cache_dir_str_.empty()) {
            return resolved_model.parent_path();
        }
        fs::path p(trt_cache_dir_str_);
        if (p.is_absolute() || fs::is_directory(p)) return p;
        fs::path repo_rel = get_executable_dir().parent_path() / p;
        if (fs::is_directory(repo_rel.parent_path()) || fs::is_directory(repo_rel)) return repo_rel;
        return p;
    }

    void ensure_ready() {
        fs::path resolved = resolve_model_path();
        fs::path cache_dir = resolve_trt_cache_dir(resolved);
        if (force_reload_ || !backend_.is_loaded_for(resolved, prefer_trt_, cache_dir)) {
            backend_.load(resolved, prefer_trt_, cache_dir);
            force_reload_ = false;
            reset_tree(true);
        }
    }

    const std::string& active_ep() const noexcept { return backend_.active_ep(); }
    [[nodiscard]] bool trt_fallback_used() const noexcept { return backend_.trt_fallback_used(); }
    [[nodiscard]] const std::string& last_trt_error() const noexcept { return backend_.last_trt_error(); }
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

    struct SearchLimits {
        int target_nodes = -1;
        double soft_ms = -1.0;
        double hard_ms = -1.0;
        bool is_clock_tc = false;
        bool infinite = false;
    };

    struct SearchResult {
        chess::Move best_move{};
        float win_prob = 0.5f;
        double elapsed_ms = 0.0;
        int total_sims = 0;
        int total_evals = 0;
        int max_depth = 1;
        int mate_score = 0;  // >0 matto forzato in N mosse per noi, <0 matto subito in N mosse
        int64_t tb_hits = 0;
        int tb_cp_score = 0;
        bool root_tb_hit = false;
        bool early_stopped = false;
    };

    SearchResult search(
        const chess::Board& root_board_in,
        uint64_t base_zhash,
        const std::vector<chess::Move>& game_moves,
        const std::unordered_map<uint64_t, int>& game_hash_counts_in,
        const SearchLimits& limits,
        std::atomic<bool>& stop_flag
    ) {
        auto t0 = std::chrono::steady_clock::now();
        SyzygyManager::instance().ensure_initialized();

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

        // 0. Root DTZ Syzygy (`tb_probe_root`) PRIMA di MCTS e SENZA GPU se `popcount <= TB_LARGEST` e `cr == 0`
        if (TB_LARGEST > 0 && board.cr == 0 &&
            static_cast<unsigned>(std::popcount(board.occ())) <= TB_LARGEST) {
            unsigned tb_results[TB_MAX_MOVES];
            unsigned tb_res = probe_syzygy_root_dtz(board, tb_results);
            if (tb_res != TB_RESULT_FAILED &&
                tb_res != TB_RESULT_CHECKMATE &&
                tb_res != TB_RESULT_STALEMATE) {
                chess::Move tb_mv = match_fathom_move(root_legal, tb_res);
                if (!tb_mv.is_null()) {
                    unsigned wdl = TB_GET_WDL(tb_res);
                    unsigned dtz = TB_GET_DTZ(tb_res);

                    // Se in vantaggio (TB_WIN / TB_CURSED_WIN), evita mosse non irreversibili che ripetono
                    // una posizione gia' vista in partita quando esiste un'alternativa parimenti vincente.
                    auto repeats_in_game = [&](chess::Move cand) noexcept -> bool {
                        chess::UndoInfo u_rep;
                        board.make_move(cand, u_rep);
                        bool rep = false;
                        if (board.halfmove_clock > 0) {
                            auto it = game_hash_counts_in.find(board.zhash);
                            rep = (it != game_hash_counts_in.end() && it->second >= 1);
                        }
                        board.unmake_move(cand, u_rep);
                        return rep;
                    };

                    if ((wdl == TB_WIN || wdl == TB_CURSED_WIN) && repeats_in_game(tb_mv)) {
                        chess::Move best_non_rep{};
                        unsigned best_alt_dtz = UINT32_MAX;
                        for (int idx = 0; idx < TB_MAX_MOVES && tb_results[idx] != TB_RESULT_FAILED; ++idx) {
                            unsigned r = tb_results[idx];
                            if (TB_GET_WDL(r) != wdl) continue;
                            unsigned r_dtz = TB_GET_DTZ(r);
                            if (wdl == TB_WIN && r_dtz + board.halfmove_clock > 100) continue;
                            chess::Move cand = match_fathom_move(root_legal, r);
                            if (cand.is_null() || repeats_in_game(cand)) continue;
                            if (best_non_rep.is_null() || r_dtz < best_alt_dtz) {
                                best_non_rep = cand;
                                best_alt_dtz = r_dtz;
                            }
                        }
                        if (!best_non_rep.is_null()) {
                            tb_mv = best_non_rep;
                            dtz = best_alt_dtz;
                        }
                    }

                    chess::UndoInfo u_m1;
                    board.make_move(tb_mv, u_m1);
                    const bool is_imm_mate = board.is_checkmate();
                    board.unmake_move(tb_mv, u_m1);

                    res.best_move = tb_mv;
                    res.root_tb_hit = true;
                    res.tb_hits = 1;
                    res.total_sims = 1;
                    res.total_evals = 0;
                    res.max_depth = 1;

                    if (is_imm_mate) {
                        res.mate_score = 1;
                        res.win_prob = 1.0f;
                    } else {
                        const int clamped_dtz = static_cast<int>(std::min<unsigned>(dtz, 4095u));
                        switch (wdl) {
                            case TB_WIN:
                                res.tb_cp_score = TB_CP_WIN_BASE - clamped_dtz;
                                res.win_prob = 1.0f;
                                break;
                            case TB_CURSED_WIN:
                                res.tb_cp_score = 1;
                                res.win_prob = 0.51f;
                                break;
                            case TB_DRAW:
                                res.tb_cp_score = 0;
                                res.win_prob = 0.50f;
                                break;
                            case TB_BLESSED_LOSS:
                                res.tb_cp_score = -1;
                                res.win_prob = 0.49f;
                                break;
                            case TB_LOSS:
                            default:
                                res.tb_cp_score = -(TB_CP_WIN_BASE - clamped_dtz);
                                res.win_prob = 0.0f;
                                break;
                        }
                    }

                    reset_tree(false);
                    last_chosen_move_ = tb_mv;
                    res.elapsed_ms = elapsed_since_ms(t0);
                    return res;
                }
            }
        }

        ensure_ready();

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

        // 2. Mossa forzata unica (senza sprecare simulazioni se tempo limitato o EarlyStop attivo)
        const bool has_time_budget = (limits.hard_ms > 0.0);
        if (root_legal.size() == 1 && !limits.infinite && (has_time_budget || early_stop_)) {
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
            res.early_stopped = (limits.target_nodes > 1 || has_time_budget);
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

        // Guardia onda GPU (~8ms su budget normali, ~2ms su micro-budget) per rispettare rigorosamente hard_ms
        const double wave_guard_ms = (limits.hard_ms > 40.0) ? 8.0 : 2.0;
        const double hard_deadline_ms = has_time_budget ? std::max(2.0, limits.hard_ms - wave_guard_ms) : 1e18;
        const double soft_deadline_ms = has_time_budget
                                            ? std::min(std::max(2.0, limits.soft_ms), hard_deadline_ms)
                                            : 1e18;
        const int max_sims = (limits.target_nodes > 0)
                                 ? limits.target_nodes
                                 : ((has_time_budget || limits.infinite) ? 50'000'000 : 800);

        int sims_launched = 0;
        int sims_completed = 0;
        int max_seldepth = 1;
        bool early_stop_triggered = false;
        bool time_stop_triggered = false;
        slots_[0].reset_cpu();
        slots_[1].reset_cpu();
        bool slot_active[2] = {false, false};

        auto should_continue = [&]() noexcept -> bool {
            if (stop_flag.load(std::memory_order_relaxed)) return false;
            if (early_stop_triggered || time_stop_triggered) return false;
            if (root->is_proven()) return false;
            if (sims_launched >= max_sims) return false;
            if (has_time_budget) {
                const double el = elapsed_since_ms(t0);
                if (el >= hard_deadline_ms) return false;
                if (!limits.is_clock_tc && el >= soft_deadline_ms) return false;
            }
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
                    } else {
                        const bool can_probe_tb_leaf =
                            (TB_LARGEST > 0 && board.cr == 0 && board.halfmove_clock == 0 &&
                             static_cast<unsigned>(std::popcount(board.occ())) <= TB_LARGEST);

                        if (!can_probe_tb_leaf && board.halfmove_clock < 100 && tt_.get(zh) != nullptr) {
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
                                const unsigned tb_wdl = can_probe_tb_leaf ? probe_syzygy_leaf_wdl(board) : TB_RESULT_FAILED;
                                if (tb_wdl != TB_RESULT_FAILED) {
                                    ++res.tb_hits;
                                    if (tb_wdl == TB_WIN) {
                                        node->mark_proven(ProvenState::PROVEN_WIN, TB_PROVEN_PLY_BASE);
                                        finish_backprop(path, 1.0f);
                                    } else if (tb_wdl == TB_LOSS) {
                                        node->mark_proven(ProvenState::PROVEN_LOSS, TB_PROVEN_PLY_BASE);
                                        finish_backprop(path, 0.0f);
                                    } else {
                                        node->mark_proven(ProvenState::PROVEN_DRAW, 0);
                                        finish_backprop(path, draw_value_for_side(board.side, root_color));
                                    }
                                } else if (const auto* cached = (board.halfmove_clock < 100) ? tt_.get(zh) : nullptr) {
                                    expand_node(node, cached->moves, cached->priors);
                                    finish_backprop(path, cached->wp);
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
                    }
                }

                for (int i = pushed - 1; i >= 0; --i) {
                    board.unmake_move(pushed_moves[i], undos[i]);
                }
            }

            for (const auto& dp : deflected_paths) {
                cancel_virtual_loss(dp);
            }

            if (!early_stop_triggered && can_early_stop(root.get(), sims_completed, max_sims, limits.target_nodes)) {
                early_stop_triggered = true;
            }
            if (limits.is_clock_tc && !time_stop_triggered && !early_stop_triggered) {
                bool is_es = false;
                if (check_clock_wave_stop(root.get(), sims_completed, elapsed_since_ms(t0), soft_deadline_ms, hard_deadline_ms, is_es)) {
                    time_stop_triggered = true;
                    if (is_es) early_stop_triggered = true;
                }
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

            if (!early_stop_triggered && can_early_stop(root.get(), sims_completed, max_sims, limits.target_nodes)) {
                early_stop_triggered = true;
            }
            if (limits.is_clock_tc && !time_stop_triggered && !early_stop_triggered) {
                bool is_es = false;
                if (check_clock_wave_stop(root.get(), sims_completed, elapsed_since_ms(t0), soft_deadline_ms, hard_deadline_ms, is_es)) {
                    time_stop_triggered = true;
                    if (is_es) early_stop_triggered = true;
                }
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
            if (best_win_ch->mate_plies < TB_PROVEN_PLY_BASE) {
                int plies = static_cast<int>(best_win_ch->mate_plies) + 1;
                res.mate_score = (plies + 1) / 2;
            }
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
            if (best_loss_ch->mate_plies < TB_PROVEN_PLY_BASE) {
                int plies = static_cast<int>(best_loss_ch->mate_plies) + 1;
                res.mate_score = -((plies + 1) / 2);
            }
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

    // Controllo Time Management tra le onde GPU (soft_ms + EarlyStop + estensione su mosse incerte fino a hard_ms)
    [[nodiscard]] bool check_clock_wave_stop(
        const MCTSNode* root,
        int sims_done,
        double elapsed_ms,
        double soft_deadline_ms,
        double hard_deadline_ms,
        bool& out_is_early_stop
    ) const noexcept {
        out_is_early_stop = false;
        if (elapsed_ms >= hard_deadline_ms) return true;
        if (root->legal_moves.size() <= 1) {
            out_is_early_stop = true;
            return true;
        }

        const MCTSNode* ch1 = nullptr;
        const MCTSNode* ch2 = nullptr;
        bool has_proven_draw = false;
        for (const auto& ch_ptr : root->children) {
            const MCTSNode* ch = ch_ptr.get();
            if (ch->proven_state == ProvenState::PROVEN_DRAW) has_proven_draw = true;
            if (!ch1 || ch->visits > ch1->visits ||
                (ch->visits == ch1->visits && ch->prior > ch1->prior)) {
                ch2 = ch1;
                ch1 = ch;
            } else if (!ch2 || ch->visits > ch2->visits ||
                       (ch->visits == ch2->visits && ch->prior > ch2->prior)) {
                ch2 = ch;
            }
        }

        if (!ch1 || ch1->visits <= 0) {
            return elapsed_ms >= soft_deadline_ms;
        }

        const int n1 = ch1->visits;
        const int n2 = (ch2 != nullptr) ? ch2->visits : 0;
        const double draw_q = static_cast<double>(std::clamp(0.5f - contempt_, 0.01f, 0.99f));
        const double q1 = (ch1->proven_state == ProvenState::PROVEN_LOSS)
                              ? 1.0
                              : ((ch1->proven_state == ProvenState::PROVEN_WIN)
                                     ? 0.0
                                     : ((ch1->proven_state == ProvenState::PROVEN_DRAW)
                                            ? draw_q
                                            : (1.0 - ch1->value_sum / static_cast<double>(n1))));
        double q2 = 0.0;
        if (ch2 != nullptr && n2 > 0) {
            if (ch2->proven_state == ProvenState::PROVEN_LOSS) q2 = 1.0;
            else if (ch2->proven_state == ProvenState::PROVEN_WIN) q2 = 0.0;
            else if (ch2->proven_state == ProvenState::PROVEN_DRAW) q2 = draw_q;
            else q2 = 1.0 - ch2->value_sum / static_cast<double>(n2);
        }

        // 1) EarlyStop prima di soft_ms se una mossa domina nettamente visite e Q-value
        if (early_stop_ && sims_done >= 64 && elapsed_ms >= 0.42 * soft_deadline_ms && elapsed_ms < soft_deadline_ms) {
            const bool safe_state = (ch1->proven_state != ProvenState::PROVEN_WIN &&
                                     ch1->proven_state != ProvenState::PROVEN_DRAW);
            const bool safe_draw = (!has_proven_draw || q1 > draw_q);
            if (safe_state && safe_draw &&
                static_cast<double>(n1) >= 0.80 * static_cast<double>(sims_done) &&
                n1 >= n2 * 3 + 32 &&
                q1 >= q2 + 0.025) {
                out_is_early_stop = true;
                return true;
            }
        }

        if (elapsed_ms < soft_deadline_ms) return false;

        // 2) Raggiunto soft_ms: estende oltre soft_ms (fino a min(hard_deadline_ms, 1.65 * soft_deadline_ms))
        //    solo in caso di reale instabilità tattica / sorpasso in corso (il 2° candidato ha Q nettamente
        //    superiore al leader attuale ed è vicino nelle visite).
        if (early_stop_ && n2 > 0) {
            const bool tactical_overtake = (static_cast<double>(n1) < 1.25 * static_cast<double>(n2)) &&
                                           (q2 > q1 + 0.020);
            const double panic_cap_ms = std::min(hard_deadline_ms, soft_deadline_ms * 1.65);
            if (tactical_overtake && elapsed_ms < panic_cap_ms) {
                return false;
            }
        }
        return true;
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

    std::string model_path_str_ = "runs/minichess_v2_2d_r1/model_fp16.onnx";
    std::string trt_cache_dir_str_;
    float mat_weight_ = 0.05f;
    float contempt_ = 0.05f;
    int batch_size_ = 32;
    int move_overhead_ms_ = 100;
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
    std::atomic<bool> searching{false};
    std::atomic<bool> search_is_infinite{false};
    std::mutex cout_mtx;

    // ------------------------------------------------------------------
    // Worker di ricerca PERSISTENTE (un solo OS thread per tutta la vita del
    // processo). ONNX Runtime CUDA EP alloca un PerThreadContext (cuDNN/cuBLAS
    // handle + CUDA Graph) per ogni thread che chiama Run(): creare un nuovo
    // std::thread a ogni "go" esauriva le risorse GPU dopo ~200 ricerche
    // (CUDNN_STATUS_INTERNAL_ERROR su cudnnCreate). Tutte le chiamate ORT
    // (ensure_ready + search) girano ora sempre su questo thread.
    // ------------------------------------------------------------------
    std::mutex job_mtx;
    std::condition_variable job_cv;
    std::function<void()> job;
    bool job_pending = false;
    bool job_running = false;
    bool worker_quit = false;

    std::thread search_thread([&]() noexcept {
        for (;;) {
            std::function<void()> j;
            {
                std::unique_lock<std::mutex> lk(job_mtx);
                job_cv.wait(lk, [&] { return job_pending || worker_quit; });
                if (!job_pending) return;  // worker_quit e nessun job residuo
                j = std::move(job);
                job = nullptr;
                job_pending = false;
                job_running = true;
            }
            try {
                if (j) j();
            } catch (...) {
            }
            {
                std::lock_guard<std::mutex> lk(job_mtx);
                job_running = false;
            }
            job_cv.notify_all();
        }
    });

    auto wait_worker_idle = [&]() noexcept {
        std::unique_lock<std::mutex> lk(job_mtx);
        job_cv.wait(lk, [&] { return !job_pending && !job_running; });
    };

    auto post_job = [&](std::function<void()> fn) {
        {
            std::lock_guard<std::mutex> lk(job_mtx);
            job = std::move(fn);
            job_pending = true;
        }
        job_cv.notify_all();
    };

    auto run_on_worker_sync = [&](std::function<void()> fn) {
        wait_worker_idle();
        std::exception_ptr ep;
        post_job([&]() {
            try {
                fn();
            } catch (...) {
                ep = std::current_exception();
            }
        });
        wait_worker_idle();
        if (ep) std::rethrow_exception(ep);
    };

    // Helper rigoroso: segnala stop e attende che la ricerca corrente sia finita
    // prima di toccare engine/pos o lanciare una nuova ricerca.
    auto join_search_thread = [&]() noexcept {
        stop_flag.store(true, std::memory_order_release);
        wait_worker_idle();
        searching.store(false, std::memory_order_release);
        search_is_infinite.store(false, std::memory_order_relaxed);
    };

    // RAII: stop + terminazione + join del worker anche su eccezione/uscita anticipata.
    struct SearchThreadGuard {
        std::function<void()> fn;
        ~SearchThreadGuard() { fn(); }
    } search_guard{[&]() noexcept {
        join_search_thread();
        {
            std::lock_guard<std::mutex> lk(job_mtx);
            worker_quit = true;
        }
        job_cv.notify_all();
        if (search_thread.joinable()) {
            try {
                search_thread.join();
            } catch (...) {
            }
        }
    }};

    std::string line;
    while (std::getline(std::cin, line)) {
        line = trim_str(line);
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        std::string cmd_l = to_lower_ascii(cmd);

        try {
        if (cmd_l == "uci") {
            std::lock_guard<std::mutex> lk(cout_mtx);
            std::cout << "id name MiniChess-22M Native C++20\n"
                      << "id author MiniChess Team\n"
                      << "option name ModelPath type string default runs/minichess_v2_2d_r1/model_fp16.onnx\n"
                      << "option name Backend type combo default onnx var trt var onnx\n"
                      << "option name TrtCacheDir type string default <empty>\n"
                      << "option name SyzygyPath type string default <empty>\n"
                      << "option name MoveOverhead type spin default 100 min 0 max 5000\n"
                      << "option name MatWeight type string default 0.05\n"
                      << "option name Contempt type string default 0.05\n"
                      << "option name BatchSize type spin default 32 min 1 max 64\n"
                      << "option name DoubleBuffer type check default false\n"
                      << "option name CPuctInit type string default 1.75\n"
                      << "option name CPuctFactor type string default 2.50\n"
                      << "option name CPuctBase type string default 19652.0\n"
                      << "option name FPUReduction type string default 0.20\n"
                      << "option name EarlyStop type check default true\n"
                      << "uciok\n"
                      << std::flush;
        } else if (cmd_l == "isready") {
            if (!searching.load(std::memory_order_acquire)) {
                join_search_thread();
                try {
                    run_on_worker_sync([&]() { engine.ensure_ready(); });
                    std::lock_guard<std::mutex> lk(cout_mtx);
                    if (engine.trt_fallback_used()) {
                        std::cout << "info string Backend=trt fallback to " << engine.active_ep()
                                  << " (" << engine.last_trt_error() << ")\n";
                    } else {
                        std::cout << "info string Active EP: " << engine.active_ep() << "\n";
                    }
                    std::cout << "readyok\n" << std::flush;
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lk(cout_mtx);
                    std::cout << "info string ERROR loading ONNX model: " << e.what() << "\n"
                              << "readyok\n"
                              << std::flush;
                }
            } else {
                std::lock_guard<std::mutex> lk(cout_mtx);
                std::cout << "readyok\n" << std::flush;
            }
        } else if (cmd_l == "setoption") {
            join_search_thread();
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
                } else if (name_l == "backend" || name_l == "executionprovider") {
                    std::string vl = to_lower_ascii(opt_val);
                    engine.set_prefer_trt(vl == "trt" || vl == "tensorrt");
                } else if (name_l == "trtcachedir") {
                    engine.set_trt_cache_dir(opt_val);
                } else if (name_l == "syzygypath") {
                    engine.set_syzygy_path(opt_val);
                } else if (name_l == "moveoverhead" || name_l == "move overhead") {
                    engine.set_move_overhead_ms(std::stoi(opt_val));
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
                }
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(cout_mtx);
                std::cout << "info string Invalid option value for " << opt_name << ": " << e.what() << "\n"
                          << std::flush;
            }
        } else if (cmd_l == "ucinewgame") {
            join_search_thread();
            engine.reset_tree(true);
            pos.set_startpos();
        } else if (cmd_l == "position") {
            join_search_thread();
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
            join_search_thread();

            int nodes = -1;
            int movetime = -1;
            int wtime = -1, btime = -1, winc = 0, binc = 0, movestogo = -1;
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

            NativeMCTSEngine::SearchLimits limits{};
            limits.target_nodes = nodes;
            limits.infinite = infinite;

            if (!infinite) {
                if (movetime > 0) {
                    const double mv_d = static_cast<double>(movetime);
                    const double max_ovh = static_cast<double>(std::max(4, engine.move_overhead_ms()));
                    const double margin = std::clamp(mv_d * 0.05, 4.0, max_ovh);
                    limits.hard_ms = std::max(5.0, mv_d - margin);
                    limits.soft_ms = limits.hard_ms;
                    limits.is_clock_tc = false;
                } else {
                    const int time_left = (pos.board.side == chess::WHITE) ? wtime : btime;
                    const int inc = std::max(0, (pos.board.side == chess::WHITE) ? winc : binc);
                    if (time_left > 0) {
                        const double tl = static_cast<double>(time_left);
                        const double inc_d = static_cast<double>(inc);
                        const double margin_ms = static_cast<double>(std::max(0, engine.move_overhead_ms()));
                        const double div = (movestogo > 0)
                                               ? std::min(26.0, static_cast<double>(std::max(2, movestogo)))
                                               : 26.0;

                        double soft_ms = tl / div + inc_d * 0.75;
                        double hard_ms = std::min(tl / 4.0, std::max(50.0, tl - 120.0));
                        if (tl > margin_ms + 15.0) {
                            hard_ms = std::min(hard_ms, tl - margin_ms);
                        } else {
                            hard_ms = std::max(5.0, tl * 0.25);
                        }
                        soft_ms = std::clamp(soft_ms, 5.0, hard_ms);

                        limits.soft_ms = soft_ms;
                        limits.hard_ms = hard_ms;
                        limits.is_clock_tc = true;
                    } else if (limits.target_nodes <= 0) {
                        limits.target_nodes = 800;
                    }
                }
            }

            stop_flag.store(false, std::memory_order_relaxed);
            searching.store(true, std::memory_order_release);
            search_is_infinite.store(infinite, std::memory_order_relaxed);

            chess::Board search_board = pos.board;
            uint64_t search_base_zh = pos.base_zhash;
            std::vector<chess::Move> search_moves = pos.moves;
            auto search_counts = pos.build_game_hash_counts();

            post_job([&, search_board, search_base_zh, search_moves = std::move(search_moves), search_counts = std::move(search_counts), limits]() {
              // Fallback: mai "bestmove 0000" / righe vuote; messaggio su una sola riga.
              auto emit_error = [&](std::string msg) {
                  searching.store(false, std::memory_order_release);
                  for (char& c : msg) {
                      if (c == '\r' || c == '\n') c = ' ';
                  }
                  std::string bm = "0000";
                  try {
                      chess::Board fb = search_board;
                      chess::MoveList ml;
                      fb.generate_legal_moves(ml);
                      if (ml.size() > 0) bm = ml[0].uci();
                  } catch (...) {
                  }
                  try {
                      std::lock_guard<std::mutex> lk(cout_mtx);
                      std::cout << "info string ERROR search thread: " << msg << "\n"
                                << "bestmove " << bm << "\n" << std::flush;
                  } catch (...) {
                  }
              };
              try {
                auto res = engine.search(search_board, search_base_zh, search_moves, search_counts, limits, stop_flag);
                searching.store(false, std::memory_order_release);

                int ms_int = std::max(1, static_cast<int>(std::lround(res.elapsed_ms)));
                int64_t nps = static_cast<int64_t>(std::llround(
                    static_cast<double>(res.total_sims) / std::max(1e-6, res.elapsed_ms / 1000.0)
                ));

                std::lock_guard<std::mutex> lk(cout_mtx);
                if (res.root_tb_hit) {
                    std::cout << "info depth 1";
                    if (res.mate_score != 0) {
                        std::cout << " score mate " << res.mate_score;
                    } else {
                        std::cout << " score cp " << res.tb_cp_score;
                    }
                    std::cout << " seldepth 1"
                              << " nodes " << res.total_sims
                              << " nps " << nps
                              << " time " << ms_int
                              << " tbhits " << res.tb_hits
                              << " pv " << res.best_move.uci() << "\n"
                              << "bestmove " << res.best_move.uci() << "\n"
                              << std::flush;
                } else {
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
                    std::cout << " tbhits " << res.tb_hits
                              << " pv " << res.best_move.uci() << "\n"
                              << "bestmove " << res.best_move.uci() << "\n"
                              << std::flush;
                }
              } catch (const std::exception& e) {
                emit_error(e.what());
              } catch (...) {
                emit_error("unknown exception");
              }
            });
        } else if (cmd_l == "stop") {
            join_search_thread();
        } else if (cmd_l == "quit" || cmd_l == "exit") {
            join_search_thread();
            break;
        }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(cout_mtx);
            std::cout << "info string ERROR handling '" << cmd_l << "': " << e.what() << "\n" << std::flush;
        }
    }
    join_search_thread();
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

int run_micro_bench(
    int sims,
    int batch_size,
    const std::string& model_override,
    bool double_buf = false,
    const std::string& backend_override = ""
) {
    NativeMCTSEngine engine;
    if (!model_override.empty()) engine.set_model_path(model_override);
    if (!backend_override.empty()) {
        std::string bl = to_lower_ascii(backend_override);
        engine.set_prefer_trt(bl == "trt" || bl == "tensorrt");
    }
    engine.set_batch_size(batch_size);
    engine.set_double_buffer(double_buf);
    engine.set_early_stop(false);
    engine.ensure_ready();
    if (engine.trt_fallback_used()) {
        std::cout << "[WARN] TensorRT EP fallback -> " << engine.active_ep()
                  << " (" << engine.last_trt_error() << ")\n";
    }

    // Posizione di mediogioco tattico ricco (Siciliana Aperta) per misurare NPS reali senza scorciatoie banali
    const char* bench_fen = "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9";
    PositionState pos;
    pos.set_fen(bench_fen);

    std::atomic<bool> stop_flag{false};
    // 1 giro breve a freddo per stabilizzare frequenze clock GPU, poi reset completo di albero e TT
    {
        auto warm_counts = pos.build_game_hash_counts();
        NativeMCTSEngine::SearchLimits warm_lim{};
        warm_lim.target_nodes = 128;
        (void)engine.search(pos.board, pos.base_zhash, pos.moves, warm_counts, warm_lim, stop_flag);
        engine.reset_tree(true);
    }

    auto counts = pos.build_game_hash_counts();
    NativeMCTSEngine::SearchLimits bench_lim{};
    bench_lim.target_nodes = sims;
    auto res = engine.search(pos.board, pos.base_zhash, pos.moves, counts, bench_lim, stop_flag);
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
            std::string be = (argc >= 7) ? argv[6] : "";
            return run_micro_bench(sims, bs, mp, db, be);
        }

        run_uci_loop();
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] " << e.what() << "\n";
        return 1;
    }
    return 0;
}
