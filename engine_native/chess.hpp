#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace chess {

enum Color : uint8_t { WHITE = 0, BLACK = 1 };
constexpr Color operator~(Color c) noexcept { return static_cast<Color>(c ^ 1); }

enum PieceType : uint8_t {
    NO_PIECE = 0,
    PAWN = 1,
    KNIGHT = 2,
    BISHOP = 3,
    ROOK = 4,
    QUEEN = 5,
    KING = 6
};

constexpr int NO_SQ = 64;

enum CastlingRights : uint8_t {
    CR_NONE = 0,
    CR_WK = 1,  // White O-O   (h1)
    CR_WQ = 2,  // White O-O-O (a1)
    CR_BK = 4,  // Black O-O   (h8)
    CR_BQ = 8,  // Black O-O-O (a8)
    CR_ALL = 15
};

enum MoveFlag : uint8_t {
    FLAG_NORMAL = 0,
    FLAG_PROMO_Q = 1,
    FLAG_PROMO_R = 2,
    FLAG_PROMO_B = 3,
    FLAG_PROMO_N = 4,
    FLAG_EP = 5,
    FLAG_CASTLE = 6
};

struct Move {
    uint16_t raw = 0;

    constexpr Move() noexcept = default;
    constexpr explicit Move(uint16_t r) noexcept : raw(r) {}
    constexpr Move(int from, int to, MoveFlag fl = FLAG_NORMAL) noexcept
        : raw(static_cast<uint16_t>((from & 63) | ((to & 63) << 6) | (static_cast<uint16_t>(fl) << 12))) {}

    [[nodiscard]] constexpr bool is_null() const noexcept { return raw == 0; }
    [[nodiscard]] constexpr int from() const noexcept { return raw & 63; }
    [[nodiscard]] constexpr int to() const noexcept { return (raw >> 6) & 63; }
    [[nodiscard]] constexpr MoveFlag flags() const noexcept { return static_cast<MoveFlag>(raw >> 12); }
    [[nodiscard]] constexpr bool is_castling() const noexcept { return flags() == FLAG_CASTLE; }
    [[nodiscard]] constexpr bool is_ep() const noexcept { return flags() == FLAG_EP; }

    [[nodiscard]] constexpr PieceType promotion() const noexcept {
        switch (flags()) {
            case FLAG_PROMO_Q: return QUEEN;
            case FLAG_PROMO_R: return ROOK;
            case FLAG_PROMO_B: return BISHOP;
            case FLAG_PROMO_N: return KNIGHT;
            default: return NO_PIECE;
        }
    }

    constexpr bool operator==(const Move& o) const noexcept { return raw == o.raw; }
    constexpr bool operator!=(const Move& o) const noexcept { return raw != o.raw; }

    [[nodiscard]] std::string uci() const {
        if (is_null()) return "0000";
        char buf[6];
        int f1 = from() & 7, r1 = from() >> 3;
        int f2 = to() & 7, r2 = to() >> 3;
        buf[0] = static_cast<char>('a' + f1);
        buf[1] = static_cast<char>('1' + r1);
        buf[2] = static_cast<char>('a' + f2);
        buf[3] = static_cast<char>('1' + r2);
        int len = 4;
        switch (flags()) {
            case FLAG_PROMO_Q: buf[len++] = 'q'; break;
            case FLAG_PROMO_R: buf[len++] = 'r'; break;
            case FLAG_PROMO_B: buf[len++] = 'b'; break;
            case FLAG_PROMO_N: buf[len++] = 'n'; break;
            default: break;
        }
        return std::string(buf, len);
    }
};

struct MoveList {
    std::array<Move, 256> moves{};
    int count = 0;

    void push_back(Move m) noexcept { moves[count++] = m; }
    [[nodiscard]] int size() const noexcept { return count; }
    [[nodiscard]] bool empty() const noexcept { return count == 0; }
    [[nodiscard]] const Move* begin() const noexcept { return moves.data(); }
    [[nodiscard]] const Move* end() const noexcept { return moves.data() + count; }
    [[nodiscard]] Move operator[](int i) const noexcept { return moves[i]; }
};

inline int pop_lsb(uint64_t& bb) noexcept {
    int sq = std::countr_zero(bb);
    bb &= bb - 1;
    return sq;
}

namespace detail {

struct AttackTables {
    std::array<uint64_t, 64> knight{};
    std::array<uint64_t, 64> king{};
    std::array<std::array<uint64_t, 64>, 2> pawn{};

    std::array<uint64_t, 64> rook_mask{};
    std::array<uint32_t, 64> rook_offset{};
    std::array<uint64_t, 102400> rook_table{};

    std::array<uint64_t, 64> bishop_mask{};
    std::array<uint32_t, 64> bishop_offset{};
    std::array<uint64_t, 5248> bishop_table{};

    std::array<uint8_t, 64> castle_spoil{};
    std::array<uint64_t, 64> queen_rays{};

    // Zobrist tables
    uint64_t zobrist_piece[2][7][64]{};
    uint64_t zobrist_cr[16]{};
    uint64_t zobrist_ep[8]{};
    uint64_t zobrist_side = 0;

    static uint64_t splitmix64(uint64_t& state) noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    static uint64_t ray_attacks(int sq, uint64_t occ, const int dirs[4][2]) noexcept {
        uint64_t atk = 0;
        int sr = sq >> 3, sf = sq & 7;
        for (int d = 0; d < 4; ++d) {
            int r = sr + dirs[d][0];
            int f = sf + dirs[d][1];
            while (r >= 0 && r < 8 && f >= 0 && f < 8) {
                uint64_t bit = 1ULL << (r * 8 + f);
                atk |= bit;
                if (occ & bit) break;
                r += dirs[d][0];
                f += dirs[d][1];
            }
        }
        return atk;
    }

    AttackTables() noexcept {
        constexpr int k_jumps[8][2] = {
            {-2, -1}, {-2, 1}, {-1, -2}, {-1, 2},
            {1, -2},  {1, 2},  {2, -1},  {2, 1}
        };
        constexpr int kg_jumps[8][2] = {
            {-1, -1}, {-1, 0}, {-1, 1}, {0, -1},
            {0, 1},   {1, -1}, {1, 0},  {1, 1}
        };
        constexpr int r_dirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        constexpr int b_dirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

        for (int sq = 0; sq < 64; ++sq) {
            int r = sq >> 3, f = sq & 7;
            uint64_t kn = 0, kg = 0, pw = 0, pb = 0;
            for (auto& j : k_jumps) {
                int nr = r + j[0], nf = f + j[1];
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kn |= 1ULL << (nr * 8 + nf);
            }
            for (auto& j : kg_jumps) {
                int nr = r + j[0], nf = f + j[1];
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kg |= 1ULL << (nr * 8 + nf);
            }
            if (r < 7) {
                if (f > 0) pw |= 1ULL << ((r + 1) * 8 + (f - 1));
                if (f < 7) pw |= 1ULL << ((r + 1) * 8 + (f + 1));
            }
            if (r > 0) {
                if (f > 0) pb |= 1ULL << ((r - 1) * 8 + (f - 1));
                if (f < 7) pb |= 1ULL << ((r - 1) * 8 + (f + 1));
            }
            knight[sq] = kn;
            king[sq] = kg;
            pawn[WHITE][sq] = pw;
            pawn[BLACK][sq] = pb;
            queen_rays[sq] = ray_attacks(sq, 0ULL, r_dirs) | ray_attacks(sq, 0ULL, b_dirs);
        }

        uint32_t r_off = 0;
        uint32_t b_off = 0;
        for (int sq = 0; sq < 64; ++sq) {
            int sr = sq >> 3, sf = sq & 7;

            uint64_t rmask = 0;
            for (int r = 1; r <= 6; ++r)
                if (r != sr) rmask |= 1ULL << (r * 8 + sf);
            for (int f = 1; f <= 6; ++f)
                if (f != sf) rmask |= 1ULL << (sr * 8 + f);
            rook_mask[sq] = rmask;
            rook_offset[sq] = r_off;

            uint64_t sub = 0;
            do {
                uint64_t idx = _pext_u64(sub, rmask);
                rook_table[r_off + idx] = ray_attacks(sq, sub, r_dirs);
                sub = (sub - rmask) & rmask;
            } while (sub != 0);
            r_off += 1U << std::popcount(rmask);

            uint64_t bmask = 0;
            for (auto& d : b_dirs) {
                int r = sr + d[0], f = sf + d[1];
                while (r >= 1 && r <= 6 && f >= 1 && f <= 6) {
                    bmask |= 1ULL << (r * 8 + f);
                    r += d[0];
                    f += d[1];
                }
            }
            bishop_mask[sq] = bmask;
            bishop_offset[sq] = b_off;

            sub = 0;
            do {
                uint64_t idx = _pext_u64(sub, bmask);
                bishop_table[b_off + idx] = ray_attacks(sq, sub, b_dirs);
                sub = (sub - bmask) & bmask;
            } while (sub != 0);
            b_off += 1U << std::popcount(bmask);
        }

        castle_spoil.fill(CR_ALL);
        castle_spoil[0] &= ~CR_WQ;   // a1
        castle_spoil[7] &= ~CR_WK;   // h1
        castle_spoil[4] &= ~(CR_WK | CR_WQ);  // e1
        castle_spoil[56] &= ~CR_BQ;  // a8
        castle_spoil[63] &= ~CR_BK;  // h8
        castle_spoil[60] &= ~(CR_BK | CR_BQ); // e8

        uint64_t seed = 0x726F6B756D696E69ULL;
        for (int c = 0; c < 2; ++c)
            for (int pt = 1; pt <= 6; ++pt)
                for (int sq = 0; sq < 64; ++sq)
                    zobrist_piece[c][pt][sq] = splitmix64(seed);
        for (int i = 0; i < 16; ++i)
            zobrist_cr[i] = splitmix64(seed);
        for (int f = 0; f < 8; ++f)
            zobrist_ep[f] = splitmix64(seed);
        zobrist_side = splitmix64(seed);
    }
};

inline const AttackTables TABLES{};

}  // namespace detail

inline uint64_t rook_attacks(int sq, uint64_t occ) noexcept {
    const auto& t = detail::TABLES;
    return t.rook_table[t.rook_offset[sq] + _pext_u64(occ, t.rook_mask[sq])];
}

inline uint64_t bishop_attacks(int sq, uint64_t occ) noexcept {
    const auto& t = detail::TABLES;
    return t.bishop_table[t.bishop_offset[sq] + _pext_u64(occ, t.bishop_mask[sq])];
}

inline uint64_t queen_attacks(int sq, uint64_t occ) noexcept {
    return rook_attacks(sq, occ) | bishop_attacks(sq, occ);
}

struct UndoInfo {
    PieceType captured = NO_PIECE;
    uint8_t cr = 0;
    uint8_t ep_sq = NO_SQ;
    uint16_t halfmove = 0;
    uint64_t zhash = 0;
};

class Board {
public:
    std::array<uint64_t, 7> piece_bb{};
    std::array<uint64_t, 2> color_bb{};
    std::array<PieceType, 64> piece_on{};
    Color side = WHITE;
    uint8_t cr = CR_NONE;
    uint8_t ep_sq = NO_SQ;  // Sempre canonicalizzato: != NO_SQ solo se esiste presa e.p. legale
    uint16_t halfmove_clock = 0;
    uint16_t fullmove_number = 1;
    uint64_t zhash = 0;

    static constexpr std::string_view STARTPOS_FEN =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPP"
        "P/RNBQKBNR w KQkq - 0 1";

    Board() noexcept { set_fen(STARTPOS_FEN); }
    explicit Board(std::string_view fen) noexcept { set_fen(fen); }

    [[nodiscard]] uint64_t occ() const noexcept { return color_bb[WHITE] | color_bb[BLACK]; }
    [[nodiscard]] uint64_t pieces(Color c, PieceType pt) const noexcept { return color_bb[c] & piece_bb[pt]; }

    [[nodiscard]] int king_sq(Color c) const noexcept {
        uint64_t k = pieces(c, KING);
        return k ? std::countr_zero(k) : NO_SQ;
    }

    [[nodiscard]] bool is_sq_attacked_after(
        int sq,
        Color by_color,
        uint64_t occ_after,
        int removed_enemy_sq = NO_SQ
    ) const noexcept {
        const auto& t = detail::TABLES;
        uint64_t enemy_mask = (removed_enemy_sq < 64) ? ~(1ULL << removed_enemy_sq) : ~0ULL;
        uint64_t enemy_occ = color_bb[by_color] & enemy_mask;

        if (t.pawn[~by_color][sq] & piece_bb[PAWN] & enemy_occ) return true;
        if (t.knight[sq] & piece_bb[KNIGHT] & enemy_occ) return true;
        if (t.king[sq] & piece_bb[KING] & enemy_occ) return true;
        uint64_t bq = (piece_bb[BISHOP] | piece_bb[QUEEN]) & enemy_occ;
        if (bq && (bishop_attacks(sq, occ_after) & bq)) return true;
        uint64_t rq = (piece_bb[ROOK] | piece_bb[QUEEN]) & enemy_occ;
        if (rq && (rook_attacks(sq, occ_after) & rq)) return true;
        return false;
    }

    [[nodiscard]] bool is_attacked(int sq, Color by_color) const noexcept {
        return is_sq_attacked_after(sq, by_color, occ(), NO_SQ);
    }

    [[nodiscard]] bool in_check() const noexcept {
        int ksq = king_sq(side);
        return (ksq < 64) && is_attacked(ksq, ~side);
    }

    [[nodiscard]] bool can_capture_ep_legally(int cand_ep) const noexcept {
        if (cand_ep < 0 || cand_ep >= 64) return false;
        Color us = side;
        Color them = ~us;
        int ep_rank = cand_ep >> 3;
        if ((us == WHITE && ep_rank != 5) || (us == BLACK && ep_rank != 2)) return false;

        int cap_sq = (us == WHITE) ? (cand_ep - 8) : (cand_ep + 8);
        if (!(pieces(them, PAWN) & (1ULL << cap_sq))) return false;

        int ksq = king_sq(us);
        if (ksq >= 64) return false;

        uint64_t attackers = detail::TABLES.pawn[them][cand_ep] & pieces(us, PAWN);
        uint64_t all_occ = occ();
        while (attackers) {
            int from = pop_lsb(attackers);
            uint64_t occ_after = (all_occ ^ (1ULL << from) ^ (1ULL << cap_sq)) | (1ULL << cand_ep);
            if (!is_sq_attacked_after(ksq, them, occ_after, cap_sq)) {
                return true;
            }
        }
        return false;
    }

    void clean_castling_rights() noexcept {
        uint8_t valid = 0;
        if ((cr & CR_WK) && (pieces(WHITE, KING) & (1ULL << 4)) && (pieces(WHITE, ROOK) & (1ULL << 7)))
            valid |= CR_WK;
        if ((cr & CR_WQ) && (pieces(WHITE, KING) & (1ULL << 4)) && (pieces(WHITE, ROOK) & (1ULL << 0)))
            valid |= CR_WQ;
        if ((cr & CR_BK) && (pieces(BLACK, KING) & (1ULL << 60)) && (pieces(BLACK, ROOK) & (1ULL << 63)))
            valid |= CR_BK;
        if ((cr & CR_BQ) && (pieces(BLACK, KING) & (1ULL << 60)) && (pieces(BLACK, ROOK) & (1ULL << 56)))
            valid |= CR_BQ;
        cr = valid;
    }

    [[nodiscard]] uint64_t compute_zhash() const noexcept {
        const auto& t = detail::TABLES;
        uint64_t h = 0;
        for (int c = 0; c < 2; ++c) {
            for (int pt = PAWN; pt <= KING; ++pt) {
                uint64_t bb = color_bb[c] & piece_bb[pt];
                while (bb) {
                    int sq = pop_lsb(bb);
                    h ^= t.zobrist_piece[c][pt][sq];
                }
            }
        }
        h ^= t.zobrist_cr[cr];
        if (ep_sq != NO_SQ) h ^= t.zobrist_ep[ep_sq & 7];
        if (side == BLACK) h ^= t.zobrist_side;
        return h;
    }

    bool set_fen(std::string_view fen) noexcept {
        piece_bb.fill(0ULL);
        color_bb.fill(0ULL);
        piece_on.fill(NO_PIECE);
        side = WHITE;
        cr = CR_NONE;
        ep_sq = NO_SQ;
        halfmove_clock = 0;
        fullmove_number = 1;

        while (!fen.empty() && fen.front() == ' ') fen.remove_prefix(1);
        if (fen.empty()) return false;

        auto next_tok = [&]() -> std::string_view {
            while (!fen.empty() && fen.front() == ' ') fen.remove_prefix(1);
            size_t sp = fen.find(' ');
            if (sp == std::string_view::npos) {
                auto res = fen;
                fen = {};
                return res;
            }
            auto res = fen.substr(0, sp);
            fen.remove_prefix(sp + 1);
            return res;
        };

        std::string_view placement = next_tok();
        std::string_view stm = next_tok();
        std::string_view castling = next_tok();
        std::string_view ep_str = next_tok();
        std::string_view hm_str = next_tok();
        std::string_view fm_str = next_tok();

        if (placement.empty() || stm.empty() || castling.empty() || ep_str.empty()) return false;

        int r = 7, f = 0;
        for (char ch : placement) {
            if (ch == '/') {
                if (f != 8 || r == 0) return false;
                --r;
                f = 0;
            } else if (ch >= '1' && ch <= '8') {
                f += (ch - '0');
                if (f > 8) return false;
            } else {
                if (f >= 8) return false;
                Color c = (ch >= 'A' && ch <= 'Z') ? WHITE : BLACK;
                char lc = static_cast<char>(ch | 32);
                PieceType pt = NO_PIECE;
                switch (lc) {
                    case 'p': pt = PAWN; break;
                    case 'n': pt = KNIGHT; break;
                    case 'b': pt = BISHOP; break;
                    case 'r': pt = ROOK; break;
                    case 'q': pt = QUEEN; break;
                    case 'k': pt = KING; break;
                    default: return false;
                }
                int sq = r * 8 + f;
                uint64_t bit = 1ULL << sq;
                piece_bb[pt] |= bit;
                color_bb[c] |= bit;
                piece_on[sq] = pt;
                ++f;
            }
        }
        if (r != 0 || f != 8) return false;

        side = (stm[0] == 'b' || stm[0] == 'B') ? BLACK : WHITE;

        if (castling != "-") {
            for (char ch : castling) {
                switch (ch) {
                    case 'K': cr |= CR_WK; break;
                    case 'Q': cr |= CR_WQ; break;
                    case 'k': cr |= CR_BK; break;
                    case 'q': cr |= CR_BQ; break;
                    default: break;
                }
            }
        }
        clean_castling_rights();

        if (ep_str.size() >= 2 && ep_str[0] >= 'a' && ep_str[0] <= 'h' && ep_str[1] >= '1' && ep_str[1] <= '8') {
            int cand_ep = (ep_str[1] - '1') * 8 + (ep_str[0] - 'a');
            if (can_capture_ep_legally(cand_ep)) {
                ep_sq = static_cast<uint8_t>(cand_ep);
            }
        }

        if (!hm_str.empty()) {
            int hm = 0;
            for (char ch : hm_str) if (ch >= '0' && ch <= '9') hm = hm * 10 + (ch - '0');
            halfmove_clock = static_cast<uint16_t>(hm);
        }
        if (!fm_str.empty()) {
            int fm = 0;
            for (char ch : fm_str) if (ch >= '0' && ch <= '9') fm = fm * 10 + (ch - '0');
            fullmove_number = static_cast<uint16_t>(std::max(1, fm));
        }

        zhash = compute_zhash();
        return true;
    }

    void generate_legal_moves(MoveList& out) const noexcept {
        out.count = 0;
        const auto& t = detail::TABLES;
        const Color us = side;
        const Color them = ~us;
        const uint64_t us_occ = color_bb[us];
        const uint64_t them_occ = color_bb[them];
        const uint64_t all_occ = us_occ | them_occ;
        const uint64_t empty = ~all_occ;

        const int ksq = king_sq(us);
        if (ksq >= 64) return;
        const bool currently_in_check = is_sq_attacked_after(ksq, them, all_occ, NO_SQ);
        const uint64_t k_rays = t.queen_rays[ksq];

        auto try_add_non_king = [&](Move mv) noexcept {
            int from = mv.from();
            int to = mv.to();
            if (!currently_in_check && !(k_rays & (1ULL << from))) {
                out.push_back(mv);
                return;
            }
            uint64_t occ_after = (all_occ ^ (1ULL << from)) | (1ULL << to);
            if (!is_sq_attacked_after(ksq, them, occ_after, to)) {
                out.push_back(mv);
            }
        };

        auto add_pawn_moves = [&](int from, int to, bool is_promo) noexcept {
            if (is_promo) {
                if (!currently_in_check && !(k_rays & (1ULL << from))) {
                    out.push_back(Move(from, to, FLAG_PROMO_Q));
                    out.push_back(Move(from, to, FLAG_PROMO_R));
                    out.push_back(Move(from, to, FLAG_PROMO_B));
                    out.push_back(Move(from, to, FLAG_PROMO_N));
                    return;
                }
                uint64_t occ_after = (all_occ ^ (1ULL << from)) | (1ULL << to);
                if (!is_sq_attacked_after(ksq, them, occ_after, to)) {
                    out.push_back(Move(from, to, FLAG_PROMO_Q));
                    out.push_back(Move(from, to, FLAG_PROMO_R));
                    out.push_back(Move(from, to, FLAG_PROMO_B));
                    out.push_back(Move(from, to, FLAG_PROMO_N));
                }
            } else {
                try_add_non_king(Move(from, to, FLAG_NORMAL));
            }
        };

        // 1. Pedoni
        uint64_t pawns = pieces(us, PAWN);
        if (us == WHITE) {
            uint64_t single = (pawns << 8) & empty;
            uint64_t promo_push = single & 0xFF00000000000000ULL;
            uint64_t quiet_push = single & ~0xFF00000000000000ULL;
            uint64_t dbl = ((quiet_push & 0x0000000000FF0000ULL) << 8) & empty;

            while (quiet_push) {
                int to = pop_lsb(quiet_push);
                try_add_non_king(Move(to - 8, to, FLAG_NORMAL));
            }
            while (dbl) {
                int to = pop_lsb(dbl);
                try_add_non_king(Move(to - 16, to, FLAG_NORMAL));
            }
            while (promo_push) {
                int to = pop_lsb(promo_push);
                add_pawn_moves(to - 8, to, true);
            }

            uint64_t cap_l = ((pawns & ~0x0101010101010101ULL) << 7) & them_occ;
            uint64_t cap_r = ((pawns & ~0x8080808080808080ULL) << 9) & them_occ;
            while (cap_l) {
                int to = pop_lsb(cap_l);
                add_pawn_moves(to - 7, to, (to >> 3) == 7);
            }
            while (cap_r) {
                int to = pop_lsb(cap_r);
                add_pawn_moves(to - 9, to, (to >> 3) == 7);
            }
        } else {
            uint64_t single = (pawns >> 8) & empty;
            uint64_t promo_push = single & 0x00000000000000FFULL;
            uint64_t quiet_push = single & ~0x00000000000000FFULL;
            uint64_t dbl = ((quiet_push & 0x0000FF0000000000ULL) >> 8) & empty;

            while (quiet_push) {
                int to = pop_lsb(quiet_push);
                try_add_non_king(Move(to + 8, to, FLAG_NORMAL));
            }
            while (dbl) {
                int to = pop_lsb(dbl);
                try_add_non_king(Move(to + 16, to, FLAG_NORMAL));
            }
            while (promo_push) {
                int to = pop_lsb(promo_push);
                add_pawn_moves(to + 8, to, true);
            }

            uint64_t cap_l = ((pawns & ~0x0101010101010101ULL) >> 9) & them_occ;
            uint64_t cap_r = ((pawns & ~0x8080808080808080ULL) >> 7) & them_occ;
            while (cap_l) {
                int to = pop_lsb(cap_l);
                add_pawn_moves(to + 9, to, (to >> 3) == 0);
            }
            while (cap_r) {
                int to = pop_lsb(cap_r);
                add_pawn_moves(to + 7, to, (to >> 3) == 0);
            }
        }

        // En-passant
        if (ep_sq != NO_SQ) {
            int cap_sq = (us == WHITE) ? (ep_sq - 8) : (ep_sq + 8);
            uint64_t ep_pawns = t.pawn[them][ep_sq] & pawns;
            while (ep_pawns) {
                int from = pop_lsb(ep_pawns);
                uint64_t occ_after = (all_occ ^ (1ULL << from) ^ (1ULL << cap_sq)) | (1ULL << ep_sq);
                if (!is_sq_attacked_after(ksq, them, occ_after, cap_sq)) {
                    out.push_back(Move(from, ep_sq, FLAG_EP));
                }
            }
        }

        // 2. Cavalli
        uint64_t knights = pieces(us, KNIGHT);
        while (knights) {
            int from = pop_lsb(knights);
            uint64_t targets = t.knight[from] & ~us_occ;
            while (targets) {
                int to = pop_lsb(targets);
                try_add_non_king(Move(from, to, FLAG_NORMAL));
            }
        }

        // 3. Alfieri
        uint64_t bishops = pieces(us, BISHOP);
        while (bishops) {
            int from = pop_lsb(bishops);
            uint64_t targets = bishop_attacks(from, all_occ) & ~us_occ;
            while (targets) {
                int to = pop_lsb(targets);
                try_add_non_king(Move(from, to, FLAG_NORMAL));
            }
        }

        // 4. Torri
        uint64_t rooks = pieces(us, ROOK);
        while (rooks) {
            int from = pop_lsb(rooks);
            uint64_t targets = rook_attacks(from, all_occ) & ~us_occ;
            while (targets) {
                int to = pop_lsb(targets);
                try_add_non_king(Move(from, to, FLAG_NORMAL));
            }
        }

        // 5. Donne
        uint64_t queens = pieces(us, QUEEN);
        while (queens) {
            int from = pop_lsb(queens);
            uint64_t targets = queen_attacks(from, all_occ) & ~us_occ;
            while (targets) {
                int to = pop_lsb(targets);
                try_add_non_king(Move(from, to, FLAG_NORMAL));
            }
        }

        // 6. Re + Arrocchi
        uint64_t k_targets = t.king[ksq] & ~us_occ;
        while (k_targets) {
            int to = pop_lsb(k_targets);
            uint64_t occ_after = (all_occ ^ (1ULL << ksq)) | (1ULL << to);
            if (!is_sq_attacked_after(to, them, occ_after, to)) {
                out.push_back(Move(ksq, to, FLAG_NORMAL));
            }
        }

        if (!currently_in_check) {
            if (us == WHITE) {
                if ((cr & CR_WK) && !(all_occ & 0x60ULL)) {  // f1, g1
                    if (!is_sq_attacked_after(5, BLACK, all_occ, NO_SQ) &&
                        !is_sq_attacked_after(6, BLACK, all_occ, NO_SQ)) {
                        out.push_back(Move(4, 6, FLAG_CASTLE));
                    }
                }
                if ((cr & CR_WQ) && !(all_occ & 0x0EULL)) {  // b1, c1, d1
                    if (!is_sq_attacked_after(3, BLACK, all_occ, NO_SQ) &&
                        !is_sq_attacked_after(2, BLACK, all_occ, NO_SQ)) {
                        out.push_back(Move(4, 2, FLAG_CASTLE));
                    }
                }
            } else {
                if ((cr & CR_BK) && !(all_occ & (0x60ULL << 56))) {  // f8, g8
                    if (!is_sq_attacked_after(61, WHITE, all_occ, NO_SQ) &&
                        !is_sq_attacked_after(62, WHITE, all_occ, NO_SQ)) {
                        out.push_back(Move(60, 62, FLAG_CASTLE));
                    }
                }
                if ((cr & CR_BQ) && !(all_occ & (0x0EULL << 56))) {  // b8, c8, d8
                    if (!is_sq_attacked_after(59, WHITE, all_occ, NO_SQ) &&
                        !is_sq_attacked_after(58, WHITE, all_occ, NO_SQ)) {
                        out.push_back(Move(60, 58, FLAG_CASTLE));
                    }
                }
            }
        }
    }

    [[nodiscard]] bool has_any_legal_move() const noexcept {
        MoveList ml;
        generate_legal_moves(ml);
        return !ml.empty();
    }

    [[nodiscard]] bool is_checkmate() const noexcept {
        return in_check() && !has_any_legal_move();
    }

    void make_move(Move mv, UndoInfo& u) noexcept {
        const auto& t = detail::TABLES;
        const Color us = side;
        const Color them = ~us;
        const int from = mv.from();
        const int to = mv.to();
        const MoveFlag fl = mv.flags();
        const PieceType pt = piece_on[from];

        u.cr = cr;
        u.ep_sq = ep_sq;
        u.halfmove = halfmove_clock;
        u.zhash = zhash;
        u.captured = NO_PIECE;

        if (ep_sq != NO_SQ) zhash ^= t.zobrist_ep[ep_sq & 7];
        zhash ^= t.zobrist_cr[cr];
        ep_sq = NO_SQ;

        // Rimuovi pezzo dalla casa di partenza
        uint64_t from_bit = 1ULL << from;
        uint64_t to_bit = 1ULL << to;
        piece_bb[pt] ^= from_bit;
        color_bb[us] ^= from_bit;
        piece_on[from] = NO_PIECE;
        zhash ^= t.zobrist_piece[us][pt][from];

        if (fl == FLAG_EP) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            uint64_t cap_bit = 1ULL << cap_sq;
            u.captured = PAWN;
            piece_bb[PAWN] ^= cap_bit;
            color_bb[them] ^= cap_bit;
            piece_on[cap_sq] = NO_PIECE;
            zhash ^= t.zobrist_piece[them][PAWN][cap_sq];
        } else if (piece_on[to] != NO_PIECE) {
            PieceType cap_pt = piece_on[to];
            u.captured = cap_pt;
            piece_bb[cap_pt] ^= to_bit;
            color_bb[them] ^= to_bit;
            zhash ^= t.zobrist_piece[them][cap_pt][to];
        }

        PieceType placed_pt = mv.promotion();
        if (placed_pt == NO_PIECE) placed_pt = pt;
        piece_bb[placed_pt] |= to_bit;
        color_bb[us] |= to_bit;
        piece_on[to] = placed_pt;
        zhash ^= t.zobrist_piece[us][placed_pt][to];

        if (fl == FLAG_CASTLE) {
            int r_from = 0, r_to = 0;
            if (to == 6) { r_from = 7; r_to = 5; }
            else if (to == 2) { r_from = 0; r_to = 3; }
            else if (to == 62) { r_from = 63; r_to = 61; }
            else { r_from = 56; r_to = 59; }
            uint64_t rf_bit = 1ULL << r_from;
            uint64_t rt_bit = 1ULL << r_to;
            piece_bb[ROOK] ^= (rf_bit | rt_bit);
            color_bb[us] ^= (rf_bit | rt_bit);
            piece_on[r_from] = NO_PIECE;
            piece_on[r_to] = ROOK;
            zhash ^= t.zobrist_piece[us][ROOK][r_from] ^ t.zobrist_piece[us][ROOK][r_to];
        }

        cr &= t.castle_spoil[from] & t.castle_spoil[to];
        zhash ^= t.zobrist_cr[cr];

        side = them;
        zhash ^= t.zobrist_side;

        if (pt == PAWN || u.captured != NO_PIECE) {
            halfmove_clock = 0;
        } else {
            ++halfmove_clock;
        }
        if (us == BLACK) ++fullmove_number;

        if (pt == PAWN && ((from ^ to) == 16)) {
            int cand_ep = (from + to) >> 1;
            if (can_capture_ep_legally(cand_ep)) {
                ep_sq = static_cast<uint8_t>(cand_ep);
                zhash ^= t.zobrist_ep[ep_sq & 7];
            }
        }
    }

    void unmake_move(Move mv, const UndoInfo& u) noexcept {
        const Color them = side;
        const Color us = ~them;
        const int from = mv.from();
        const int to = mv.to();
        const MoveFlag fl = mv.flags();

        side = us;
        cr = u.cr;
        ep_sq = u.ep_sq;
        halfmove_clock = u.halfmove;
        zhash = u.zhash;
        if (us == BLACK) --fullmove_number;

        PieceType placed_pt = piece_on[to];
        PieceType orig_pt = (mv.promotion() != NO_PIECE) ? PAWN : placed_pt;

        uint64_t from_bit = 1ULL << from;
        uint64_t to_bit = 1ULL << to;

        piece_bb[placed_pt] ^= to_bit;
        color_bb[us] ^= to_bit;
        piece_on[to] = NO_PIECE;

        piece_bb[orig_pt] |= from_bit;
        color_bb[us] |= from_bit;
        piece_on[from] = orig_pt;

        if (fl == FLAG_EP) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            uint64_t cap_bit = 1ULL << cap_sq;
            piece_bb[PAWN] |= cap_bit;
            color_bb[them] |= cap_bit;
            piece_on[cap_sq] = PAWN;
        } else if (u.captured != NO_PIECE) {
            piece_bb[u.captured] |= to_bit;
            color_bb[them] |= to_bit;
            piece_on[to] = u.captured;
        } else if (fl == FLAG_CASTLE) {
            int r_from = 0, r_to = 0;
            if (to == 6) { r_from = 7; r_to = 5; }
            else if (to == 2) { r_from = 0; r_to = 3; }
            else if (to == 62) { r_from = 63; r_to = 61; }
            else { r_from = 56; r_to = 59; }
            uint64_t rf_bit = 1ULL << r_from;
            uint64_t rt_bit = 1ULL << r_to;
            piece_bb[ROOK] ^= (rf_bit | rt_bit);
            color_bb[us] ^= (rf_bit | rt_bit);
            piece_on[r_to] = NO_PIECE;
            piece_on[r_from] = ROOK;
        }
    }

    [[nodiscard]] Move parse_uci_move(std::string_view uci_str) const noexcept {
        MoveList ml;
        generate_legal_moves(ml);
        for (Move m : ml) {
            if (m.uci() == uci_str) return m;
        }
        // Supporto arrocchi King-to-Rook (e1h1/e1a1/e8h8/e8a8)
        if (uci_str == "e1h1") return parse_uci_move("e1g1");
        if (uci_str == "e1a1") return parse_uci_move("e1c1");
        if (uci_str == "e8h8") return parse_uci_move("e8g8");
        if (uci_str == "e8a8") return parse_uci_move("e8c8");
        return Move{};
    }

    // Confronto bitboard O(1) identico a _boards_same_position() in mcts_engine.py
    [[nodiscard]] bool same_position(const Board& o) const noexcept {
        return side == o.side &&
               cr == o.cr &&
               ep_sq == o.ep_sq &&
               color_bb == o.color_bb &&
               piece_bb == o.piece_bb;
    }

    // Identico a chess.Board.is_insufficient_material()
    [[nodiscard]] bool is_insufficient_material() const noexcept {
        if (piece_bb[PAWN] | piece_bb[ROOK] | piece_bb[QUEEN]) return false;
        uint64_t knights = piece_bb[KNIGHT];
        uint64_t bishops = piece_bb[BISHOP];
        int n_minors = std::popcount(knights | bishops);
        if (n_minors <= 1) return true;  // K vs K, K+N vs K, K+B vs K
        if (knights == 0ULL) {
            constexpr uint64_t LIGHT_SQ = 0x55AA55AA55AA55AAULL;
            constexpr uint64_t DARK_SQ = 0xAA55AA55AA55AA55ULL;
            bool has_light = (bishops & LIGHT_SQ) != 0ULL;
            bool has_dark = (bishops & DARK_SQ) != 0ULL;
            if (!has_light || !has_dark) return true;
        }
        return false;
    }

    // Identico a play_hostile.find_immediate_mate(board)
    [[nodiscard]] Move find_immediate_mate() noexcept {
        MoveList ml;
        generate_legal_moves(ml);
        UndoInfo u;
        for (Move mv : ml) {
            make_move(mv, u);
            bool mate = is_checkmate();
            unmake_move(mv, u);
            if (mate) return mv;
        }
        return Move{};
    }

    // Identico bit-per-bit a encode_fen_fast() / _fill_board_tokens()
    template <typename T>
    void encode_tokens(T* out) const noexcept {
        std::memset(out, 0, 69 * sizeof(T));
        const bool is_white = (side == WHITE);
        const uint64_t own_occ = color_bb[is_white ? WHITE : BLACK];
        const uint64_t opp_occ = color_bb[is_white ? BLACK : WHITE];
        const int flip = is_white ? 0 : 56;

        for (int pt = PAWN; pt <= KING; ++pt) {
            uint64_t bb = piece_bb[pt] & own_occ;
            while (bb) {
                int sq = pop_lsb(bb);
                out[sq ^ flip] = static_cast<T>(pt);
            }
            bb = piece_bb[pt] & opp_occ;
            const T opp_tok = static_cast<T>(pt + 6);
            while (bb) {
                int sq = pop_lsb(bb);
                out[sq ^ flip] = opp_tok;
            }
        }

        if (is_white) {
            out[64] = static_cast<T>((cr & CR_WK) ? 14 : 13);
            out[65] = static_cast<T>((cr & CR_WQ) ? 16 : 15);
            out[66] = static_cast<T>((cr & CR_BK) ? 18 : 17);
            out[67] = static_cast<T>((cr & CR_BQ) ? 20 : 19);
        } else {
            out[64] = static_cast<T>((cr & CR_BK) ? 14 : 13);
            out[65] = static_cast<T>((cr & CR_BQ) ? 16 : 15);
            out[66] = static_cast<T>((cr & CR_WK) ? 18 : 17);
            out[67] = static_cast<T>((cr & CR_WQ) ? 20 : 19);
        }

        out[68] = static_cast<T>((ep_sq != NO_SQ) ? (21 + (ep_sq & 7)) : 29);
    }

    // Identico a trt_backend.board_material_wp()
    [[nodiscard]] float material_wp() const noexcept {
        const uint64_t w = color_bb[WHITE];
        const uint64_t b = color_bb[BLACK];
        int diff =
            100 * (std::popcount(piece_bb[PAWN] & w) - std::popcount(piece_bb[PAWN] & b)) +
            320 * (std::popcount(piece_bb[KNIGHT] & w) - std::popcount(piece_bb[KNIGHT] & b)) +
            330 * (std::popcount(piece_bb[BISHOP] & w) - std::popcount(piece_bb[BISHOP] & b)) +
            500 * (std::popcount(piece_bb[ROOK] & w) - std::popcount(piece_bb[ROOK] & b)) +
            900 * (std::popcount(piece_bb[QUEEN] & w) - std::popcount(piece_bb[QUEEN] & b));

        if (side == BLACK) diff = -diff;
        diff = std::clamp(diff, -2500, 2500);
        return static_cast<float>(1.0 / (1.0 + std::exp(-0.00368208 * static_cast<double>(diff))));
    }
};

inline uint64_t perft(Board& b, int depth) noexcept {
    if (depth <= 0) return 1ULL;
    MoveList ml;
    b.generate_legal_moves(ml);
    if (depth == 1) return static_cast<uint64_t>(ml.size());
    uint64_t nodes = 0;
    UndoInfo u;
    for (Move mv : ml) {
        b.make_move(mv, u);
        nodes += perft(b, depth - 1);
        b.unmake_move(mv, u);
    }
    return nodes;
}

}  // namespace chess
