import math
import time
from collections import OrderedDict

import chess
import chess.polyglot
import numpy as np

from minichess import UCI_TO_ID, flip_uci
from play_hostile import find_immediate_mate
from trt_backend import FastChessEvaluator

TT_CACHE_CAPACITY = 32_768
_ZOBRIST_HASH = chess.polyglot.ZobristHasher(chess.polyglot.POLYGLOT_RANDOM_ARRAY)

# ID canonici per il fix arrocco (standard UCI e1g1/e1c1 vs King-to-Rook Lichess e1h1/e1a1)
_CASTLE_KS_STD = UCI_TO_ID["e1g1"]
_CASTLE_KS_K2R = UCI_TO_ID["e1h1"]
_CASTLE_QS_STD = UCI_TO_ID["e1c1"]
_CASTLE_QS_K2R = UCI_TO_ID["e1a1"]


def _build_move_luts() -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Precalcola tabelle intere O(1) (from_sq, to_sq, promo) -> move_id canonico senza stringhe UCI."""
    w_lut = [-1] * (64 * 64 * 8)
    b_lut = [-1] * (64 * 64 * 8)
    for sq1 in range(64):
        for sq2 in range(64):
            if sq1 == sq2:
                continue
            for promo in (0, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
                mv = chess.Move(sq1, sq2, promo if promo else None)
                u = mv.uci()
                key = (sq1 << 9) | (sq2 << 3) | promo
                wid = UCI_TO_ID.get(u, -1)
                if wid >= 0:
                    w_lut[key] = wid
                bid = UCI_TO_ID.get(flip_uci(u), -1)
                if bid >= 0:
                    b_lut[key] = bid
    return tuple(w_lut), tuple(b_lut)


_WHITE_MOVE_LUT, _BLACK_MOVE_LUT = _build_move_luts()


def extract_legal_logits(
    board: chess.Board,
    legal_moves: tuple[chess.Move, ...] | list[chess.Move],
    policy_logits: np.ndarray,
) -> np.ndarray:
    """
    Estrae i logit delle mosse legali in prospettiva canonica senza allocare stringhe UCI.
    Se board.is_castling(move) è True, usa max(logits[std_id], logits[k2r_id])
    (e1g1 <-> e1h1 corto, e1c1 <-> e1a1 lungo).
    """
    n = len(legal_moves)
    if n == 0:
        return np.empty((0,), dtype=np.float64)

    lut = _WHITE_MOVE_LUT if board.turn == chess.WHITE else _BLACK_MOVE_LUT
    mids = [
        lut[(mv.from_square << 9) | (mv.to_square << 3) | (mv.promotion or 0)]
        for mv in legal_moves
    ]
    logits = policy_logits[mids].astype(np.float64)
    if -1 in mids:
        for i, mid in enumerate(mids):
            if mid < 0:
                logits[i] = -1e9

    if board.castling_rights:
        for i, mv in enumerate(legal_moves):
            if board.is_castling(mv):
                if (mv.to_square & 7) > (mv.from_square & 7):
                    std_v = float(policy_logits[_CASTLE_KS_STD])
                    k2r_v = float(policy_logits[_CASTLE_KS_K2R])
                else:
                    std_v = float(policy_logits[_CASTLE_QS_STD])
                    k2r_v = float(policy_logits[_CASTLE_QS_K2R])
                logits[i] = std_v if std_v >= k2r_v else k2r_v

    return logits


class MCTSNode:
    """Nodo leggero e aciclico dell'albero MCTS (senza parent: zero cicli GC)."""

    __slots__ = (
        "move",
        "prior",
        "visits",
        "value_sum",
        "virtual_loss",
        "children",
        "legal_moves",
        "priors",
        "next_unvis_idx",
        "zhash",
        "is_terminal",
        "terminal_value",
        "is_expanded",
    )

    def __init__(
        self,
        move: chess.Move | None = None,
        prior: float = 0.0,
    ):
        self.move = move
        self.prior = float(prior)
        self.visits = 0
        self.value_sum = 0.0
        self.virtual_loss = 0.0
        self.children: dict[chess.Move, MCTSNode] = {}
        self.legal_moves: tuple[chess.Move, ...] = ()
        self.priors: np.ndarray | tuple[float, ...] = ()
        self.next_unvis_idx: int = 0
        self.zhash: int = 0
        self.is_terminal = False
        self.terminal_value = 0.0
        self.is_expanded = False


def _boards_same_position(a: chess.Board, b: chess.Board) -> bool:
    """Confronto bitboard O(1) sulla posizione scacchistica esatta (senza contatori semimosse)."""
    if (
        a.turn != b.turn
        or a.occupied != b.occupied
        or a.occupied_co[chess.WHITE] != b.occupied_co[chess.WHITE]
        or a.pawns != b.pawns
        or a.knights != b.knights
        or a.bishops != b.bishops
        or a.rooks != b.rooks
        or a.queens != b.queens
        or a.kings != b.kings
        or a.clean_castling_rights() != b.clean_castling_rights()
    ):
        return False
    ep_a = a.has_legal_en_passant()
    if ep_a != b.has_legal_en_passant():
        return False
    return (not ep_a) or (a.ep_square == b.ep_square)


def _compute_legal_priors(
    board: chess.Board,
    legal_moves: tuple[chess.Move, ...],
    policy_logits: np.ndarray,
) -> np.ndarray:
    """Estrae i logit delle sole mosse legali (con fix arrocco King-to-Rook) e calcola la softmax."""
    n = len(legal_moves)
    if n == 0:
        return np.empty((0,), dtype=np.float32)
    if n == 1:
        return np.ones((1,), dtype=np.float32)

    logits = extract_legal_logits(board, legal_moves, policy_logits)
    logits -= np.max(logits)
    probs = np.exp(np.clip(logits, -80.0, 0.0))
    s = float(probs.sum())
    if s <= 0.0 or not math.isfinite(s):
        return np.full(n, 1.0 / n, dtype=np.float32)
    return (probs / s).astype(np.float32)


def _prepare_sorted_entry(
    board: chess.Board,
    legal_moves: tuple[chess.Move, ...],
    policy_logits: np.ndarray,
    wp_val: float,
) -> tuple[tuple[chess.Move, ...], np.ndarray, float]:
    """Calcola i prior legali e ordina mosse/prior in ordine decrescente (array float32 compatto anti-GC)."""
    priors_np = _compute_legal_priors(board, legal_moves, policy_logits)
    n = len(legal_moves)
    if n <= 1:
        return legal_moves, np.ascontiguousarray(priors_np, dtype=np.float32), wp_val
    order = np.argsort(priors_np)[::-1]
    sorted_moves = tuple(legal_moves[int(i)] for i in order)
    sorted_priors = np.ascontiguousarray(priors_np[order], dtype=np.float32)
    return sorted_moves, sorted_priors, wp_val


def _expand_node(
    node: MCTSNode,
    sorted_moves: tuple[chess.Move, ...],
    sorted_priors: np.ndarray | tuple[float, ...],
) -> None:
    """Espansione lazy O(1): i figli MCTSNode vengono istanziati solo quando selezionati da PUCT."""
    node.legal_moves = sorted_moves
    node.priors = sorted_priors
    node.next_unvis_idx = 0
    node.is_expanded = True


def _build_game_hash_counts(board: chess.Board) -> tuple[dict[int, int], int]:
    """
    Costruisce i conteggi Zobrist della storia partita dall'ultima mossa irreversibile
    (entro halfmove_clock) senza chiamare board.copy(stack=True), lasciando board intatta.
    """
    root_zh = _ZOBRIST_HASH(board)
    counts: dict[int, int] = {root_zh: 1}
    n_back = min(len(board.move_stack), int(board.halfmove_clock))
    if n_back <= 0:
        return counts, root_zh

    popped: list[chess.Move] = []
    try:
        for _ in range(n_back):
            popped.append(board.pop())
            zh = _ZOBRIST_HASH(board)
            counts[zh] = counts.get(zh, 0) + 1
    finally:
        for mv in reversed(popped):
            board.push(mv)
    return counts, root_zh


class BatchedMCTSEngine:
    """
    Motore MCTS/PUCT GPU-batched stile Lc0 / ChessTransformer (Turbo Zero-FEN):
      - Selezione PUCT single-pass con FPU Reduction basata sulla somma dei prior visitati
      - Virtual Loss Batching (B=32) con riempimento effettivo sui soli cache-miss GPU
      - Push/pop in-place senza board.copy(stack=True) + Zobrist repetition O(1)
      - find_immediate_mate eseguito solo alla radice e sui figli diretti di profondità 1
      - Tree Reuse automatico tra mosse consecutive della stessa partita
      - LRU Transposition Cache da 50.000 posizioni indicizzata da Zobrist hash a 64 bit
    """

    def __init__(
        self,
        run_name: str = "minichess_22m_r4",
        backend: str = "cudagraph",
        batch_size: int = 32,
        mat_weight: float = 0.05,
        c_puct: float = 1.5,
        fpu_reduction: float = 0.20,
        evaluator=None,
        n_loops_override: int | None = None,
        contempt: float = 0.0,
    ):
        self.run_name = run_name
        self.backend = backend
        self.batch_size = max(1, int(batch_size))
        self.mat_weight = float(mat_weight)
        self.c_puct = float(c_puct)
        self.fpu_reduction = float(fpu_reduction)
        self.n_loops_override = n_loops_override
        self.contempt = float(contempt)
        self.evaluator = (
            evaluator
            if evaluator is not None
            else FastChessEvaluator(
                run_name=run_name,
                backend=backend,
                batch_size=self.batch_size,
                mat_weight=self.mat_weight,
                n_loops_override=n_loops_override,
            )
        )
        self._has_eval_boards = hasattr(self.evaluator, "eval_boards")

        self.max_cache_size = TT_CACHE_CAPACITY
        self.tt_cache: OrderedDict[int, tuple[tuple[chess.Move, ...], tuple[float, ...], float]] = OrderedDict()

        self._root: MCTSNode | None = None
        self._root_board: chess.Board | None = None
        self._root_moves: tuple[chess.Move, ...] = ()
        self._last_chosen_move: chess.Move | None = None

    def reset_tree(self, clear_cache: bool = False) -> None:
        """Azzera l'albero MCTS salvato (e opzionalmente la LRU Transposition Cache)."""
        self._root = None
        self._root_board = None
        self._root_moves = ()
        self._last_chosen_move = None
        if clear_cache:
            self.tt_cache.clear()

    def _tt_get(self, zhash: int) -> tuple[tuple[chess.Move, ...], tuple[float, ...], float] | None:
        entry = self.tt_cache.get(zhash)
        if entry is not None:
            self.tt_cache.move_to_end(zhash)
        return entry

    def _tt_put(
        self,
        zhash: int,
        entry: tuple[tuple[chess.Move, ...], tuple[float, ...], float],
    ) -> None:
        if zhash in self.tt_cache:
            self.tt_cache.move_to_end(zhash)
            self.tt_cache[zhash] = entry
        else:
            self.tt_cache[zhash] = entry
            if len(self.tt_cache) > self.max_cache_size:
                self.tt_cache.popitem(last=False)

    def _eval_board_batch(self, boards: list[chess.Board]) -> tuple[np.ndarray, np.ndarray]:
        if self._has_eval_boards:
            return self.evaluator.eval_boards(boards, deduplicate=False)
        return self.evaluator.eval_fens([b.fen() for b in boards])

    def close(self) -> None:
        """Libera esplicitamente albero, TT cache ed evaluator (inclusi grafi/buffer CUDA)."""
        self.reset_tree(clear_cache=True)
        if self.evaluator is not None and hasattr(self.evaluator, "close"):
            self.evaluator.close()
        self.evaluator = None

    @staticmethod
    def _sanitize_subtree(root: MCTSNode) -> MCTSNode:
        """Pulisce virtual_loss residui e flag terminali relativi alla vecchia profondità 1."""
        root.move = None
        root.virtual_loss = 0.0
        root.is_terminal = False
        stack = [root]
        while stack:
            nd = stack.pop()
            nd.virtual_loss = 0.0
            if nd is not root and nd.is_terminal and not nd.is_expanded and nd.terminal_value == 1.0:
                nd.is_terminal = False
                nd.terminal_value = 0.0
            if nd.children:
                stack.extend(nd.children.values())
        return root

    def _obtain_root(
        self,
        board: chess.Board,
        game_hash_counts: dict[int, int],
        root_zh: int,
    ) -> MCTSNode:
        """Recupera il sottoalbero compatibile con la nuova board o reinizializza in sicurezza."""
        if self._root is None or self._root_board is None:
            return MCTSNode()

        # Protezione anti-ripetizione: se una posizione compare già >=2 volte nella partita
        # o l'halfmove_clock è vicino a 100, i vecchi Q-value non riflettono i nuovi vincoli di patta.
        if board.halfmove_clock >= 90 or any(c >= 2 for c in game_hash_counts.values()):
            return MCTSNode()

        curr_moves = tuple(board.move_stack)
        prev_moves = self._root_moves

        # Caso standard: board mantiene il move_stack della partita
        if curr_moves or prev_moves:
            n_prev = len(prev_moves)
            if len(curr_moves) >= n_prev and curr_moves[:n_prev] == prev_moves:
                delta = curr_moves[n_prev:]
                if len(delta) == 0 and _boards_same_position(self._root_board, board):
                    return self._sanitize_subtree(self._root)
                tb = self._root_board.copy(stack=False)
                node: MCTSNode | None = self._root
                for mv in delta:
                    if mv not in tb.legal_moves or node is None or not node.children:
                        node = None
                        break
                    tb.push(mv)
                    node = node.children.get(mv)
                if node is not None and _boards_same_position(tb, board):
                    return self._sanitize_subtree(node)
            return MCTSNode()

        # Caso chiamante stateless (chess.Board(fen) senza move_stack): ricerca via Zobrist + verifica bitboard
        start_board = chess.Board()
        if _boards_same_position(board, start_board) and not _boards_same_position(self._root_board, start_board):
            return MCTSNode()
        if (self._root.zhash in (0, root_zh)) and _boards_same_position(board, self._root_board):
            return self._sanitize_subtree(self._root)

        if self._root.children:
            tb = self._root_board.copy(stack=False)
            for mv1, ch1 in self._root.children.items():
                tb.push(mv1)
                if (ch1.zhash in (0, root_zh)) and _boards_same_position(tb, board):
                    return self._sanitize_subtree(ch1)
                tb.pop()

            cand_first = []
            if self._last_chosen_move is not None and self._last_chosen_move in self._root.children:
                cand_first.append(self._last_chosen_move)
            cand_first.extend(m for m in self._root.children if m != self._last_chosen_move)

            for mv1 in cand_first:
                ch1 = self._root.children[mv1]
                if not ch1.children:
                    continue
                tb.push(mv1)
                for mv2, ch2 in ch1.children.items():
                    tb.push(mv2)
                    if (ch2.zhash in (0, root_zh)) and _boards_same_position(tb, board):
                        return self._sanitize_subtree(ch2)
                    tb.pop()
                tb.pop()

        return MCTSNode()

    def _save_root_state(
        self,
        root: MCTSNode,
        board: chess.Board,
        chosen_move: chess.Move | None,
    ) -> None:
        self._root = root
        self._root_board = board.copy(stack=False)
        self._root_moves = tuple(board.move_stack)
        self._last_chosen_move = chosen_move

    def _select_child(self, node: MCTSNode) -> tuple[chess.Move, MCTSNode]:
        """Selezione PUCT O(visited) con istanziazione lazy del miglior figlio non ancora visitato."""
        tot_n = node.visits + node.virtual_loss - 1.0
        c_puct_sqrt = self.c_puct * math.sqrt(tot_n if tot_n > 1.0 else 1.0)

        visited_prior_sum = 0.0
        best_ch: MCTSNode | None = None
        best_score = -1e18
        extra_unvis_ch: MCTSNode | None = None
        extra_unvis_prior = -1.0

        for ch in node.children.values():
            eff_n = ch.visits + ch.virtual_loss
            pr = ch.prior
            if eff_n > 0.0:
                visited_prior_sum += pr
                score = (ch.visits - ch.value_sum) / eff_n + c_puct_sqrt * pr / (1.0 + eff_n)
                if score > best_score:
                    best_score = score
                    best_ch = ch
            elif pr > extra_unvis_prior:
                extra_unvis_prior = pr
                extra_unvis_ch = ch

        unvis_idx = node.next_unvis_idx
        priors = node.priors
        has_next_unvis = unvis_idx < len(priors)
        cand_unvis_prior = float(priors[unvis_idx]) if has_next_unvis else -1.0
        use_extra = extra_unvis_ch is not None and extra_unvis_prior >= cand_unvis_prior
        best_unvis_prior = extra_unvis_prior if use_extra else cand_unvis_prior

        if best_unvis_prior >= 0.0:
            if visited_prior_sum > 1.0:
                visited_prior_sum = 1.0
            parent_q = (node.value_sum / node.visits) if node.visits > 0 else 0.5
            fpu_val = parent_q - self.fpu_reduction * math.sqrt(visited_prior_sum)
            if fpu_val < 0.0:
                fpu_val = 0.0
            unvis_score = fpu_val + c_puct_sqrt * best_unvis_prior
            if unvis_score > best_score:
                if use_extra:
                    return extra_unvis_ch.move, extra_unvis_ch  # type: ignore[union-attr, return-value]
                mv = node.legal_moves[unvis_idx]
                new_ch = MCTSNode(move=mv, prior=cand_unvis_prior)
                node.children[mv] = new_ch
                node.next_unvis_idx = unvis_idx + 1
                return mv, new_ch

        return best_ch.move, best_ch  # type: ignore[union-attr, return-value]

    def _draw_value(self, depth: int) -> float:
        """Valore di una patta dal punto di vista del giocatore al tratto a profondità `depth`."""
        if self.contempt == 0.0:
            return 0.5
        v = (0.5 - self.contempt) if (depth & 1) == 0 else (0.5 + self.contempt)
        if v < 0.0:
            return 0.0
        if v > 1.0:
            return 1.0
        return v

    @staticmethod
    def _backprop(path: list[MCTSNode], leaf_value: float) -> None:
        """Rimuove virtual_loss = 1.0 e propaga il valore alternando v = 1.0 - v a ogni livello."""
        v = float(leaf_value)
        for node in reversed(path):
            vl = node.virtual_loss - 1.0
            node.virtual_loss = vl if vl > 0.0 else 0.0
            node.visits += 1
            node.value_sum += v
            v = 1.0 - v

    @staticmethod
    def _cancel_virtual_loss(path: list[MCTSNode]) -> None:
        for node in path:
            vl = node.virtual_loss - 1.0
            node.virtual_loss = vl if vl > 0.0 else 0.0

    def choose_move(
        self,
        board: chess.Board,
        simulations: int = 800,
    ) -> tuple[chess.Move | None, float, float, int]:
        """
        Esegue la ricerca MCTS GPU-batched sulla posizione corrente.
        Ritorna: (best_move, win_prob, elapsed_ms, total_evals).
        """
        t0 = time.perf_counter()
        total_evals = 0

        legal = list(board.legal_moves)
        if not legal:
            wp = 0.0 if board.is_check() else 0.5
            self.reset_tree(clear_cache=False)
            return None, wp, (time.perf_counter() - t0) * 1000.0, 0

        game_hash_counts, root_zh = _build_game_hash_counts(board)
        root = self._obtain_root(board, game_hash_counts, root_zh)
        root.zhash = root_zh

        # Controllo immediato matto in 1 alla radice su CPU
        m1 = find_immediate_mate(board)
        if m1 is not None:
            self._save_root_state(root, board, m1)
            return m1, 1.0, (time.perf_counter() - t0) * 1000.0, 1

        # Mossa forzata unica
        if len(legal) == 1:
            only_mv = legal[0]
            if only_mv in root.children and root.children[only_mv].visits > 0:
                ch = root.children[only_mv]
                wp = 1.0 - (ch.value_sum / ch.visits)
            elif root.visits > 0:
                wp = root.value_sum / root.visits
            else:
                cached_forced = self._tt_get(root_zh)
                wp = cached_forced[2] if cached_forced is not None else 0.5
            wp = float(min(1.0, max(0.0, wp)))
            self._save_root_state(root, board, only_mv)
            return only_mv, wp, (time.perf_counter() - t0) * 1000.0, 1

        # Espansione radice se non già espansa tramite Tree Reuse
        if not root.is_expanded:
            root.children.clear()
            cached_root = self._tt_get(root_zh)
            if cached_root is not None:
                sorted_moves, sorted_priors, root_wp = cached_root
            else:
                p_logits_np, wp_np = self._eval_board_batch([board])
                total_evals += 1
                root_wp = float(wp_np[0])
                sorted_moves, sorted_priors, root_wp = _prepare_sorted_entry(
                    board, tuple(legal), p_logits_np[0], root_wp
                )
                self._tt_put(root_zh, (sorted_moves, sorted_priors, root_wp))

            _expand_node(root, sorted_moves, sorted_priors)
            root.visits = 1
            root.value_sum = root_wp

        n_sims = max(0, int(simulations))
        sims_done = 0
        bs = self.batch_size
        max_wave_steps = bs * 4

        while sims_done < n_sims:
            pending_gpu: list[tuple[list[MCTSNode], MCTSNode, int]] = []
            seen_leaves: dict[int, int] = {}
            batch_meta: dict[int, tuple[chess.Board, tuple[chess.Move, ...]]] = {}
            wave_steps = 0

            try:
                while (
                    sims_done < n_sims
                    and len(batch_meta) < bs
                    and len(pending_gpu) < bs * 2
                    and wave_steps < max_wave_steps
                ):
                    sims_done += 1
                    wave_steps += 1
                    node = root
                    node.virtual_loss += 1.0
                    path = [node]
                    path_hashes: list[int] = []
                    pushed = 0
                    rep_draw = False
                    path_handled = False

                    try:
                        while node.is_expanded and not node.is_terminal and node.legal_moves:
                            mv, child = self._select_child(node)
                            board.push(mv)
                            pushed += 1
                            child.virtual_loss += 1.0
                            path.append(child)
                            node = child

                            if node.is_terminal:
                                break

                            zh = node.zhash
                            if zh == 0:
                                zh = _ZOBRIST_HASH(board)
                                node.zhash = zh

                            if game_hash_counts.get(zh, 0) + path_hashes.count(zh) + 1 >= 3:
                                if board.is_check() and board.is_checkmate():
                                    node.is_terminal = True
                                    node.terminal_value = 0.0
                                else:
                                    rep_draw = True
                                break

                            path_hashes.append(zh)

                        if rep_draw:
                            self._backprop(path, self._draw_value(pushed))
                            path_handled = True
                            continue

                        if node.is_terminal:
                            tv = self._draw_value(pushed) if node.terminal_value == 0.5 else node.terminal_value
                            self._backprop(path, tv)
                            path_handled = True
                            continue

                        node_id = id(node)
                        known_zh = seen_leaves.get(node_id)
                        if known_zh is not None:
                            pending_gpu.append((path, node, known_zh))
                            path_handled = True
                            continue

                        zh = node.zhash
                        if zh == 0:
                            zh = _ZOBRIST_HASH(board)
                            node.zhash = zh

                        if board.is_insufficient_material():
                            node.is_terminal = True
                            node.terminal_value = 0.5
                            self._backprop(path, self._draw_value(pushed))
                            path_handled = True
                            continue

                        # Matto in 1 controllato SOLO sui figli diretti della radice (profondità 1)
                        if pushed == 1 and find_immediate_mate(board) is not None:
                            node.is_terminal = True
                            node.terminal_value = 1.0
                            self._backprop(path, 1.0)
                            path_handled = True
                            continue

                        if board.halfmove_clock < 100:
                            cached = self._tt_get(zh)
                            if cached is not None:
                                c_moves, c_priors, c_wp = cached
                                _expand_node(node, c_moves, c_priors)
                                self._backprop(path, c_wp)
                                path_handled = True
                                continue

                        legal_t = tuple(board.legal_moves)
                        if not legal_t:
                            is_mate = board.is_check()
                            node.is_terminal = True
                            node.terminal_value = 0.0 if is_mate else 0.5
                            self._backprop(path, 0.0 if is_mate else self._draw_value(pushed))
                            path_handled = True
                            continue

                        if board.halfmove_clock >= 100:
                            node.is_terminal = True
                            node.terminal_value = 0.5
                            self._backprop(path, self._draw_value(pushed))
                            path_handled = True
                            continue

                        seen_leaves[node_id] = zh
                        if zh not in batch_meta:
                            batch_meta[zh] = (board.copy(stack=False), legal_t)
                        pending_gpu.append((path, node, zh))
                        path_handled = True
                    finally:
                        if not path_handled:
                            self._cancel_virtual_loss(path)
                        for _ in range(pushed):
                            board.pop()

                if pending_gpu:
                    uniq_zhs = list(batch_meta.keys())
                    uniq_boards = [batch_meta[zh][0] for zh in uniq_zhs]
                    p_logits_batch, wp_batch = self._eval_board_batch(uniq_boards)
                    total_evals += len(uniq_boards)

                    resolved: dict[int, tuple[tuple[chess.Move, ...], np.ndarray, float]] = {}
                    for idx, zh in enumerate(uniq_zhs):
                        leaf_b, legal_t = batch_meta[zh]
                        entry = _prepare_sorted_entry(
                            leaf_b, legal_t, p_logits_batch[idx], float(wp_batch[idx])
                        )
                        resolved[zh] = entry
                        self._tt_put(zh, entry)

                    for path, leaf, zh in pending_gpu:
                        s_moves, s_priors, wp_val = resolved[zh]
                        if not leaf.is_expanded:
                            _expand_node(leaf, s_moves, s_priors)
                        self._backprop(path, wp_val)
                    pending_gpu.clear()

            except Exception:
                for path, _, _ in pending_gpu:
                    self._cancel_virtual_loss(path)
                raise

        best_mv: chess.Move | None = None
        best_ch: MCTSNode | None = None
        best_rank = (-1, -1.0, -1.0)

        for ch in root.children.values():
            q_root = (1.0 - ch.value_sum / ch.visits) if ch.visits > 0 else 0.0
            rank = (ch.visits, q_root, ch.prior)
            if rank > best_rank:
                best_rank = rank
                best_mv = ch.move
                best_ch = ch

        if best_mv is None and root.legal_moves:
            best_mv = root.legal_moves[0]

        if best_ch is not None and best_ch.visits > 0:
            win_prob = 1.0 - (best_ch.value_sum / best_ch.visits)
        elif root.visits > 0:
            win_prob = root.value_sum / root.visits
        else:
            win_prob = 0.5
        win_prob = float(min(1.0, max(0.0, win_prob)))

        self._save_root_state(root, board, best_mv)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_mv, win_prob, elapsed_ms, max(sims_done, total_evals)
