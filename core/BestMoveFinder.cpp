#include "BestMoveFinder.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include "Const.hpp"
#include "Evaluator.hpp"
#include "GameState.hpp"
#include "Move.hpp"
#include "TablebaseProbe.hpp"
#include "TranspositionTable.hpp"
#include "numa.hpp"
#include "tunables.hpp"
#include "wdlModel.hpp"

#ifdef DEBUG_MACRO
int nmpVerifAllNode = 0, nmpVerifCutNode = 0, nmpVerifPassCutNode = 0, nmpVerifPassAllNode = 0;
StatVar<i64, maxHistory * 2, -maxHistory * 2> quiethistPostStat;
StatVar<i64, maxHistory, -maxHistory> capthistPostStat;
#endif

BestMoveFinder::usefull::usefull(const GameState& state, const tunables& histparameters,
                                 const NNUE& nnue)
    : nodes(0), bestMoveNodes(0), seldepth(0), tbHits(0), rootBest(rootNullMove), mainThread(true) {
    eval.init(state, nnue);
    stack[1].generator.initDangers(state);
    history.init(histparameters);
}
BestMoveFinder::usefull::usefull()
    : nodes(0),
      bestMoveNodes(0),
      seldepth(0),
      tbHits(0),
      rootBest(rootNullMove),
      mainThread(true) {}
void BestMoveFinder::usefull::reinit(const GameState& state, const NNUE& nnue) {
    nodes = 0;
    bestMoveNodes = 0;
    seldepth = 0;
    tbHits = 0;
    rootBest = rootNullMove;
    mainThread = true;
    eval.init(state, nnue);
    stack[1].generator.initDangers(state);
}

int compScoreMove(const void* a, const void* b) {
    int first = ((MoveScore*)a)->first;
    int second = ((MoveScore*)b)->first;
    return second -
           first;  // https://stackoverflow.com/questions/8115624/using-quick-sort-in-c-to-sort-in-reverse-direction-descending
}

int absoluteScore(int score, int rootDist) {
    if (score < MINIMUM + maxDepth)
        return score - rootDist;
    else if (score > MAXIMUM - maxDepth)
        return score + rootDist;
    return score;
}

string scoreToStr(int score, string precision, int material) {
    string res;
    if (score > MAXIMUM - maxDepth)
        res = ((string) "mate ") + to_string((MAXIMUM - score + 1) / 2);
    else if (score < MINIMUM + maxDepth)
        res = ((string) "mate ") + to_string((-(MAXIMUM + score)) / 2);
    else {
        int normscore = score;
        if (WDLmodel::enabled)
            normscore = WDLmodel::normalize(score, material);
        res = "cp " + to_string(normscore);
    }
    res += precision;
    if (WDLmodel::enabled) {
        const auto [w, l] = WDLmodel::wdl(score, material);
        int d = 1000 - w - l;
        res += " wdl " + to_string(w) + " " + to_string(d) + " " + to_string(l);
    }
    return res;
}

// Class to find the best in a situation

BestMoveFinder::BestMoveFinder(int memory, int baseThread)
    : shareds(prune_numa::nodeCount()), transposition(memory), stop_flag(1), helperThreads(0) {
    thread0 = baseThread;
    localSS.idThread = thread0 == -1 ? 0 : baseThread;
    for (auto& shared : shareds) {
        shared.correctionHistory.reset();
    }
}
BestMoveFinder::BestMoveFinder()
    : shareds(prune_numa::nodeCount()), transposition(hashMul), stop_flag(1), helperThreads(0) {
    localSS.idThread = 0;
    for (auto& shared : shareds) {
        shared.correctionHistory.reset();
    }
}

void BestMoveFinder::clear_helpers() {
    if (helperThreads.size() == 0)
        return;
    smp_end = true;
    for (int i = 0; i < nbThreads - 1; i++) {
        helperThreads[i].launch(-1);
        helperThreads[i].t.join();
    }
}

BestMoveFinder::~BestMoveFinder() {
    clear_helpers();
}

void BestMoveFinder::setThreads(int nT) {
    if (nT == nbThreads)
        return;
    if (nbThreads > 1) {
        clear_helpers();
    }
    if (nT == 1) {
        helperThreads.clear();
    } else {
        smp_end = false;
        helperThreads = vector<HelperThread>(nT - 1);
        for (int i = 1; i < nT; i++) {
            helperThreads[i - 1].t = thread(&BestMoveFinder::launchSMP, this, i);
        }
        for (int i = 1; i < nT; i++) {
            helperThreads[i - 1].wait_thread();
        }
    }
}

chrono::nanoseconds BestMoveFinder::getElapsedTime() {
    return timeMesure::now() - startSearch;
}

string BestMoveFinder::usefull::PVprint(LINE pvLine) {
    string resLine = "";
    for (int i = 0; i < pvLine.cmove; i++) {
        Move mv = pvLine.argMoves[i];
        if (i != 0)
            resLine += " ";
        resLine += mv.to_str();
    }
    return resLine;
}

void BestMoveFinder::usefull::transfer(int relDepth, Move move) {
    PVlines[relDepth - 1].argMoves[0] = move;
    memcpy(&PVlines[relDepth - 1].argMoves[1], PVlines[relDepth].argMoves,
           PVlines[relDepth].cmove * sizeof(int16_t));
    PVlines[relDepth - 1].cmove = PVlines[relDepth].cmove + 1;
}
void BestMoveFinder::usefull::beginLine(int relDepth) {
    PVlines[relDepth - 1].cmove = 0;
}

void BestMoveFinder::usefull::beginLineMove(int relDepth, Move move) {
    PVlines[relDepth - 1].argMoves[0] = move;
    PVlines[relDepth - 1].cmove = 1;
}

void BestMoveFinder::usefull::resetLines() {
    for (int i = 0; i < maxDepth; i++) {
        for (int j = 0; j < PVlines->cmove; j++)
            PVlines[i].argMoves[j] = nullMove;
        PVlines[i].cmove = 0;
    }
}

void BestMoveFinder::HelperThread::launch(int _relDepth) {
    relDepth = _relDepth;
    ans = 0;
    {
        lock_guard<mutex> lock(mtx);
        running = true;
    }
    cv.notify_one();
}

void BestMoveFinder::HelperThread::wait_thread() {
    unique_lock<mutex> lock(mtx);
    cv.wait(lock, [this] { return !running && isready; });
}

template <bool isPV, bool isCalc>
int BestMoveFinder::quiescenceSearch(usefull& ss, GameState& state, int alpha, int beta,
                                     int relDepth) {
    if (globtm.shouldstop_hard(ss.nodes, startSearch))
        stop_flag = 1;
    if (ss.stop(stop_flag || smp_abort))
        return 0;
    if (ss.eval.isInsufficientMaterial(state) || state.rule50_count() > 100)
        return 0;
    ss.nodes++;
    if (isPV && relDepth > ss.seldepth)
        ss.seldepth = relDepth;
    // dbyte hint;
    const int rootDist = relDepth - startRelDepth;
    __builtin_prefetch(&ss.stack[rootDist + 1]);
    const NNUE& localNNUE = prune_numa::getnnue(ss.idThread);
    if (rootDist >= maxDepth)
        return ss.eval.correctEval(ss.eval.getRaw(state.friendlyColor(), localNNUE),
                                   shareds[prune_numa::getNode(ss.idThread)].correctionHistory,
                                   state, parameters);
    bool ttHit = false;
    infoScore& ttEntry = transposition.getEntry(state, ttHit);
    if (ttHit) {
        if (!isPV) {
            int lastEval = transposition.storedScore(alpha, beta, ttEntry, rootDist);
            if (lastEval != INVALID)
                return lastEval;
        }
        // hint = transposition.getMove(ttEntry);
    }
    // Tablebase probe in quiescence
    if (tbProbe.canProbe(state, ss.eval.getNbMan())) {
        int wdl = tbProbe.probeWDL(state);
        if (wdl != TB_RESULT_INVALID) {
            ss.tbHits++;
            int tbScore = TablebaseProbe::wdlToScore(wdl, rootDist);
            int flag;
            if (wdl == TB_RESULT_WIN)
                flag = Bound::Lower;
            else if (wdl == TB_RESULT_LOSS)
                flag = Bound::Upper;
            else
                flag = Bound::Exact;
            if (flag == Bound::Exact || (flag == Bound::Upper && tbScore <= alpha) ||
                (flag == Bound::Lower && tbScore >= beta)) {
                return tbScore;
            }
        }
    }
    int& staticEval = ss.stack[rootDist].static_score;
    int& raw_eval = ss.stack[rootDist].raw_eval;
    int typeNode = Bound::Upper;
    auto& generator = ss.stack[rootDist].generator;
    bool testCheck = generator.initDangers(state);
    int bestEval = MINIMUM;
    if (!testCheck) {
        if (!isCalc) {
            if (ttHit)
                raw_eval = ttEntry.raw_eval;
            else
                raw_eval = ss.eval.getRaw(state.friendlyColor(), localNNUE);
            staticEval = ss.eval.correctEval(
                raw_eval, shareds[prune_numa::getNode(ss.idThread)].correctionHistory, state,
                parameters);
        }
        if (staticEval >= beta) {
            transposition.push(state, staticEval, Bound::Lower, nullMove, 0, raw_eval, isPV);
            return staticEval;
        }
        if (staticEval > alpha) {
            alpha = staticEval;
            typeNode = Bound::Exact;
        }
        bestEval = staticEval;
    } else {
        raw_eval = INF;
    }
    Order& order = ss.stack[rootDist].order;
    bool inCheck;
    order.nbMoves = generator.generateLegalMoves(state, inCheck, order.moves, order.dangerPositions,
                                                 !testCheck);
    if (order.nbMoves == 0 && testCheck) {
        return MINIMUM + rootDist;
    }
    order.init(state.friendlyColor(), nullMove, ss.history, rootDist, state);
    Move bestCapture;
    for (int i = 0; i < order.nbMoves; i++) {
        int flag;
        Move capture = order.pop_max(flag);
        if (bestEval >= MINIMUM + maxDepth) {
            if (state.board.isTactical(capture) && !(flag & 1))
                continue;
            else if (!state.board.isTactical(capture))
                continue;
        }
        ss.stack[rootDist].snap.save(state);
        state.playMove(capture);  // don't care about repetition
        transposition.prefetch(state);
        ss.eval.playMove(localNNUE, capture, !state.friendlyColor(), ss.stack[rootDist].snap.board,
                         state.board);
        int score = -quiescenceSearch<isPV, false>(ss, state, -beta, -alpha, relDepth + 1);
        ss.eval.undoMove(localNNUE, capture, !state.friendlyColor(), ss.stack[rootDist].snap.board,
                         state.board);
        ss.stack[rootDist].snap.restore(state);
        if (ss.stop(stop_flag || smp_abort))
            return 0;
        if (score >= beta) {
            transposition.push(state, absoluteScore(score, rootDist), Bound::Lower, capture, 0,
                               raw_eval, isPV);
            return score;
        }
        if (score > bestEval) {
            bestEval = score;
            bestCapture = capture;
            if (score > alpha) {
                alpha = score;
                typeNode = Bound::Exact;
            }
        }
    }
    transposition.push(state, absoluteScore(bestEval, rootDist), typeNode, bestCapture, 0, raw_eval,
                       isPV);
    return bestEval;
}

template <bool isPV>
inline int BestMoveFinder::Evaluate(usefull& ss, GameState& state, int alpha, int beta,
                                    int relDepth) {
    int score = quiescenceSearch<isPV, true>(ss, state, alpha, beta, relDepth);
    return score;
}

template <bool isPV, bool isRoot>
int BestMoveFinder::negamax(usefull& ss, int depth, GameState& state, int alpha, const int beta,
                            const int relDepth, bool cutnode, const Move excludedMove) {
    if (isPV)
        cutnode = false;
    if constexpr (isRoot) {
        ss.searchedMoves = 0;
    }
    bool allnode = !cutnode && !isPV;
    const int rootDist = relDepth - startRelDepth;
    const NNUE& localNNUE = prune_numa::getnnue(ss.idThread);
    if (rootDist >= maxDepth)
        return ss.eval.getScore(state.friendlyColor(),
                                shareds[prune_numa::getNode(ss.idThread)].correctionHistory, state,
                                parameters, localNNUE);
    if (isPV)
        ss.seldepth = max(ss.seldepth.load(), relDepth);
    __builtin_prefetch(&ss.stack[rootDist + 1]);
    if (MAXIMUM - rootDist <= alpha)
        return MAXIMUM - rootDist;
    if (MINIMUM + rootDist >= beta)
        return MINIMUM + rootDist;
    if (globtm.shouldstop_hard(ss.nodes, startSearch))
        stop_flag = 1;
    if (ss.stop(stop_flag || smp_abort))
        return 0;
    auto& curgenerator = ss.stack[rootDist].generator;
    auto& nextgenerator = ss.stack[rootDist + 1].generator;
    if (state.rule50_count() >= 100 || ss.eval.isInsufficientMaterial(state)) {
        if constexpr (isPV)
            ss.beginLine(rootDist);
        if (state.rule50_count() == 100) {
            if (curgenerator.isCheck()) {
                bool inCheck;
                Order& order = ss.stack[rootDist].order;
                order.nbMoves = curgenerator.generateLegalMoves(state, inCheck, order.moves,
                                                                order.dangerPositions);
                if (order.nbMoves == 0) {
                    return MINIMUM + rootDist;
                }
            }
        }
        return 0;
    }
    int& static_eval = ss.stack[rootDist].static_score;
    int& raw_eval = ss.stack[rootDist].raw_eval;
    bool ttHit = false;
    infoScore& ttEntry = transposition.getEntry(state, ttHit);
    bool inCheck = curgenerator.isCheck();
    if (!inCheck) {
        if (ttHit)
            raw_eval = ttEntry.raw_eval;
        else
            raw_eval = ss.eval.getRaw(state.friendlyColor(), localNNUE);
        static_eval = ss.eval.correctEval(
            raw_eval, shareds[prune_numa::getNode(ss.idThread)].correctionHistory, state,
            parameters);
    } else {
        static_eval = INF;
        raw_eval = INF;
    }
    // Tablebase probe in search
    int syzygy_max = INF;
    int syzygy_min = -INF;
    const int oldalpha = alpha;
    if (!isRoot && tbProbe.canProbe(state, ss.eval.getNbMan(), depth)) {
        int wdl = tbProbe.probeWDL(state);
        if (wdl != TB_RESULT_INVALID) {
            ss.tbHits++;
            int tbScore = TablebaseProbe::wdlToScore(wdl, rootDist);
            int flag;
            if (wdl == TB_RESULT_WIN)
                flag = Bound::Lower;
            else if (wdl == TB_RESULT_LOSS)
                flag = Bound::Upper;
            else
                flag = Bound::Exact;
            if (flag == Bound::Exact || (flag == Bound::Upper && tbScore <= alpha) ||
                (flag == Bound::Lower && tbScore >= beta)) {
                if constexpr (isPV)
                    ss.beginLine(rootDist);
                return tbScore;
            }
            if (isPV) {
                if (flag == Bound::Upper)
                    syzygy_max = tbScore;
                if (flag == Bound::Lower) {
                    syzygy_min = tbScore;
                    alpha = max(alpha, tbScore);
                }
            }
        }
    }
    if (depth < fracDepth ||
        (!isRoot && depth < fdepth<2> &&
         (!inCheck && (static_eval + 100 < alpha || static_eval > beta + 100)))) {
        if constexpr (isPV)
            ss.beginLine(rootDist);
        return Evaluate<isPV>(ss, state, alpha, beta, relDepth);
    }
    ss.nodes++;
    Move lastBest = nullMove;
    int expected_score = static_eval;
    if (!excludedMove && ttHit) {
        int lastEval = transposition.storedScore(alpha, beta, ttEntry, rootDist);
        if (lastEval != INVALID) {
            if (!isPV && ttEntry.depth >= depth)
                return lastEval;
            else if (abs(lastEval) < MAXIMUM - maxDepth)
                expected_score = lastEval;
        }
        lastBest = transposition.getMove(ttEntry);
    }
    u8 typeNode = Bound::Upper;
    Order& order = ss.stack[rootDist].order;
    bool improving = false;
    if ((!ttHit || ttEntry.depth + parameters.iir_validity_depth < depth) &&
        depth >= parameters.iir_min_depth && !allnode && !excludedMove)
        depth -= fracDepth;
    if (rootDist > 2)
        improving = !inCheck && ss.stack[rootDist - 2].static_score != INF &&
                    ss.stack[rootDist - 2].static_score < static_eval && !excludedMove;
    if constexpr (!isPV) {
        if (!inCheck && !excludedMove && beta > MINIMUM + maxDepth) {
            int rfp_margin;
            if (improving)
                rfp_margin = parameters.rfp_improving * depth / fracDepth;
            else
                rfp_margin = parameters.rfp_nimproving * depth / fracDepth;
            if (expected_score >= beta + rfp_margin && depth < fdepth<9>)
                return expected_score;
            int razoring_margin = parameters.razoring_margin * depth / fracDepth;
            if (abs(alpha) < MAXIMUM - maxDepth && static_eval + razoring_margin <= alpha) {
                const int score = Evaluate<false>(ss, state, alpha, alpha + 1, relDepth);
                if (score <= alpha)
                    return score;
            }
            int r = (depth * parameters.nmp_red_depth_div + parameters.nmp_red_base) / 1024;
            if (rootDist >= ss.min_nmp_ply && depth >= parameters.nmp_min_depth &&
                !ss.eval.isOnlyPawns() && static_eval >= beta) {
                ss.stack[rootDist].snap.save(state);
                state.playNullMove();
                nextgenerator.initDangers(state);
                int v =
                    -negamax<false>(ss, depth - r, state, -beta, -beta + 1, relDepth + 1, !cutnode);
                ss.stack[rootDist].snap.restore(state);
                if (v >= beta) {
                    if (depth <= fdepth<10> || ss.min_nmp_ply != 0) {
                        if (abs(v) > MAXIMUM - maxDepth)
                            return beta;
                        return v;
                    }
#ifdef DEBUG_MACRO
                    if (cutnode)
                        nmpVerifCutNode++;
                    else
                        nmpVerifAllNode++;
#endif
                    ss.min_nmp_ply = rootDist + r / fracDepth;
                    v = negamax<false>(ss, depth - r, state, beta - 1, beta, relDepth, cutnode);
                    ss.min_nmp_ply = 0;
                    if (v >= beta) {
#ifdef DEBUG_MACRO
                        if (cutnode)
                            nmpVerifPassCutNode++;
                        else
                            nmpVerifPassAllNode++;
#endif
                        return v;
                    };
                };
            }
        }
    }
    int firstMoveExtension = 0;
    if (!isRoot && ttHit && ttEntry.depth + parameters.se_validity_depth >= depth &&
        ttEntry.typeNode() != Bound::Upper && depth >= parameters.se_min_depth && !excludedMove &&
        abs(ttEntry.score) < MAXIMUM - maxDepth) {
        int goal = ttEntry.score - depth * parameters.se_dmul / (1024 * fracDepth);
        int score = negamax<false>(ss, (depth - fracDepth) / 2, state, goal - 1, goal, relDepth,
                                   cutnode, ttEntry.bestMove);
        if (ss.stop(stop_flag || smp_abort))
            return 0;
        if (score < goal) {
            firstMoveExtension += fracDepth;
            if (!isPV && score <= goal - parameters.se_dext_margin)
                firstMoveExtension += fracDepth;
        } else if (goal >= beta) {
            return goal;
        } else if (cutnode) {
            firstMoveExtension -= (int)parameters.se_cutnode_negext;
        } else if (ttEntry.score >= beta) {
            firstMoveExtension -= (int)parameters.se_negext;
        }
    }
    if (!isRoot && !excludedMove && ss.stack[rootDist - 1].static_score != INF &&
        ss.stack[rootDist].static_score != INF &&
        ss.stack[rootDist - 1].playedMove.capture == Piece::Void) {
        auto update = -(ss.stack[rootDist - 1].static_score + ss.stack[rootDist].static_score);
        ss.history.rawQuietBonus(ss.stack[rootDist - 1].playedMove,
                                 ss.stack[rootDist - 2].playedMove, ss.stack[rootDist - 1].attacked,
                                 state.enemyColor(), update);
    }
    order.nbMoves =
        curgenerator.generateLegalMoves(state, inCheck, order.moves, order.dangerPositions);
    ss.stack[rootDist].attacked = order.dangerPositions;
    if constexpr (isRoot) {
        assert(nbRootMoves > 0);
        for (int i = 0; i < nbRootMoves; i++) {
            order.moves[i] = rootMoves[i].move;
        }
        order.nbMoves = nbRootMoves;
    }
    if (order.nbMoves == 0) {
        int score;
        if (inCheck)
            score = MINIMUM + rootDist;
        else
            score = MIDDLE;
        if constexpr (isPV)
            ss.beginLine(rootDist);
        return score;
    }
    if (order.nbMoves == 1) {
        if (isRoot)
            ss.rootBest = rootMoves[0];
        ss.stack[rootDist].snap.save(state);
        ss.stack[rootDist].playedMove = state.playMove(order.moves[0]);
        transposition.prefetch(state);
        if (state.nfold(rootDist - 1)) {
            ss.stack[rootDist].snap.restore(state);
            if (isPV && 0 > alpha)
                ss.beginLineMove(rootDist, order.moves[0]);
            if constexpr (isRoot) {
                ss.searchedMoves = 1;
            }
            return MIDDLE;
        }
        ss.eval.playMove(localNNUE, order.moves[0], !state.friendlyColor(),
                         ss.stack[rootDist].snap.board, state.board);
        nextgenerator.initDangers(state);
        int sc = -negamax<isPV>(ss, depth, state, -beta, -alpha, relDepth + 1, !cutnode);
        ss.eval.undoMove(localNNUE, order.moves[0], !state.friendlyColor(),
                         ss.stack[rootDist].snap.board, state.board);
        ss.stack[rootDist].snap.restore(state);
        if (sc > alpha && isPV)
            ss.transfer(rootDist, order.moves[0]);
        if constexpr (isRoot) {
            if (!ss.stop(stop_flag || smp_abort))
                ss.searchedMoves = 1;
        }
        return sc;
    }
    order.init(state.friendlyColor(), lastBest, ss.history, rootDist, state);
    Move bestMove = nullMove;
    int bestScore = -INF;
    int triedMove = 0;
    static const int value_pieces[7] = {ss.history.parameters.pvalue,
                                        ss.history.parameters.nvalue,
                                        ss.history.parameters.bvalue,
                                        ss.history.parameters.rvalue,
                                        ss.history.parameters.qvalue,
                                        100000,
                                        0};
    for (int rankMove = 0; rankMove < order.nbMoves; rankMove++) {
        int flag;
        Move curMove = order.pop_max(flag);
        if (excludedMove == curMove)
            continue;
        i64 startNodes = ss.nodes;
        if (isRoot && verbose && ss.mainThread && DEBUG && !minimal) {
            printf("info depth %d currmove %s currmovenumber %d nodes %" PRId64 " string flag %d\n",
                   depth, curMove.to_str().c_str(), rankMove + 1, ss.nodes.load(), flag);
            fflush(stdout);
        }
        bool isKiller = ss.history.isKiller(curMove, rootDist);
        const int lmr_hist =
            isKiller ? maxHistory
                     : ss.history.getHistoryScore<TunableHist::LMR>(curMove, state.friendlyColor(),
                                                                    state, order.dangerPositions);
        if (bestScore >= MINIMUM + maxDepth && !isRoot) {
            int depth2 = (depth * depth) / (fracDepth * fracDepth);
            if (!state.board.isTactical(curMove)) {
                if (triedMove > depth2 * parameters.lmp_mul + parameters.lmp_base)
                    continue;
                const int mhp_hist =
                    isKiller ? maxHistory
                             : ss.history.getHistoryScore<TunableHist::MHP>(
                                   curMove, state.friendlyColor(), state, order.dangerPositions);
                if (mhp_hist < -parameters.mhp_mul * depth / fracDepth)
                    continue;
                const int fp_hist =
                    isKiller ? maxHistory
                             : ss.history.getHistoryScore<TunableHist::FP>(
                                   curMove, state.friendlyColor(), state, order.dangerPositions);
                int futilityValue = static_eval + (parameters.fp_base + parameters.fp_mul * depth +
                                                   fp_hist * parameters.fp_hmul / 4096) /
                                                      fracDepth;
                if (!isPV && depth <= parameters.fp_max_depth && !inCheck &&
                    futilityValue <= alpha) {
                    continue;
                }
            } else {
                int moveHistory = ss.history.getCaptScore(curMove, state.friendlyColor(), state);
                if (!isPV && moveHistory < -parameters.mchp_mul * depth2 &&
                    depth <= parameters.mhcp_max_depth)
                    continue;
            }
            int see_born = !state.board.isTactical(curMove)
                               ? -parameters.see_mul_tact * depth / fracDepth
                               : -parameters.see_mul_quiet * depth2;
            if constexpr (isPV)
                see_born -= (int)parameters.se_pv_offset;
            if (!see_ge(see_born, curMove, state, value_pieces))
                continue;
        }
#ifdef DEBUG_MACRO
        {
            int moveHistory = ss.history.getHistoryScore<TunableHist::ORDER>(
                curMove, state.friendlyColor(), state, order.dangerPositions);
            if (state.board.isTactical(curMove)) {
                capthistPostStat.update(moveHistory);
            } else {
                quiethistPostStat.update(moveHistory);
            }
        }
#endif
        int score;
        ss.stack[rootDist].snap.save(state);
        ExpendedMove curEMove = state.playMove(curMove);
        transposition.prefetch(state);
        bool isDraw = false;
        ss.stack[rootDist].searchedMoves[triedMove] = curMove;
        triedMove++;
        if (state.nfold(rootDist - 1)) {
            score = MIDDLE;
            isDraw = true;
        } else {
            ss.eval.playMove(localNNUE, curMove, !state.friendlyColor(),
                             ss.stack[rootDist].snap.board, state.board);
            bool inCheckPos = nextgenerator.initDangers(state);
            int reductionDepth = fdepth<1>;
            if (inCheckPos && firstMoveExtension == 0) {
                reductionDepth -= fdepth<1>;
            }
            if (rankMove > 0) {
                int addRedDepth = 0;
                if (rankMove > 3 && depth > parameters.lmr_min_depth) {
                    addRedDepth = static_cast<int>(parameters.lmr_base +
                                                   (log(depth) - log(fracDepth)) * log(rankMove) *
                                                       parameters.lmr_div);
                    addRedDepth -= lmr_hist * parameters.lmr_history / maxHistory;
                    addRedDepth = max(addRedDepth, 0);
                    addRedDepth /= 8;
                }
                score = -negamax<false>(ss, depth - reductionDepth - addRedDepth, state, -alpha - 1,
                                        -alpha, relDepth + 1, true);
                if (score > alpha && (score < beta || isPV || addRedDepth)) {
                    score = -negamax<isPV>(ss, depth - reductionDepth, state, -beta, -alpha,
                                           relDepth + 1, !cutnode);
                }
            } else
                score = -negamax<isPV>(ss, depth - reductionDepth + firstMoveExtension, state,
                                       -beta, -alpha, relDepth + 1, !cutnode);
            ss.eval.undoMove(localNNUE, curMove, !state.friendlyColor(),
                             ss.stack[rootDist].snap.board, state.board);
        }
        ss.stack[rootDist].snap.restore(state);
        if (ss.stop(stop_flag || smp_abort))
            return bestScore;
        ss.searchedMoves += isRoot;
        if (score >= beta) {  // no need to copy the pv, because it will fail low
                              // on the parent
            score = clamp(score, syzygy_min, syzygy_max);
            if (score > oldalpha)
                ss.beginLineMove(rootDist, curMove);
            transposition.push(state, absoluteScore(score, rootDist), Bound::Lower, curMove, depth,
                               raw_eval, isPV);
            if (isRoot) {
                ss.rootBest = rootMoves[order.moveidx[rankMove]];
            }
            ss.history.addKiller(curMove, depth, rootDist, state.friendlyColor(), state,
                                 order.dangerPositions);
            ss.history.negUpdate(ss.stack[rootDist].searchedMoves, triedMove - 1,
                                 state.friendlyColor(), depth, state, order.dangerPositions);
            if (curEMove.capture == Void && curEMove.move.getFlag() != Move::fpromo) {
                if (score > static_eval && !inCheck)
                    shareds[prune_numa::getNode(ss.idThread)].correctionHistory.update(
                        state, score - static_eval, depth);
            }
            return score;
        }
        if (score > alpha) {
            if (isRoot) {
                ss.rootBest = rootMoves[order.moveidx[rankMove]];
                ss.bestMoveNodes = ss.nodes - startNodes;
            }
            alpha = score;
            typeNode = Bound::Exact;
            bestMove = curMove;
            if constexpr (isPV) {
                if (isDraw)
                    ss.beginLineMove(rootDist, curMove);
                else
                    ss.transfer(rootDist, curMove);
            }
        }
        if (score > bestScore)
            bestScore = score;
    }
    bestScore = clamp(bestScore, syzygy_min, syzygy_max);
    if (bestScore > oldalpha && typeNode == Bound::Upper)
        ss.beginLine(rootDist);
    if ((!isRoot || typeNode != Bound::Upper) && !excludedMove) {
        transposition.push(state, absoluteScore(bestScore, rootDist), typeNode, bestMove, depth,
                           raw_eval, isPV);
    }
    if (!inCheck && (bestMove == nullMove || !state.board.isTactical(bestMove)) &&
        (typeNode != Bound::Upper || bestScore < static_eval)) {
        shareds[prune_numa::getNode(ss.idThread)].correctionHistory.update(
            state, bestScore - static_eval, depth);
    }
    return bestScore;
}

void BestMoveFinder::launchSMP(int idThread) {
    /*HelperThread& ss = helperThreads[idThread-1];
    ss.local.reinit(ss.localState);
    ss.local.mainThread = false;
    negamax<PVNode, limitWay, int, true>(ss.local, depth, ss.localState, alpha,
    beta, relDepth);*/
    int placeThread = idThread;
    if (thread0 != -1) {
        placeThread = thread0;
    }
    prune_numa::bindThread(placeThread);
    HelperThread& ss = helperThreads[idThread - 1];
    const NNUE& localNNUE = prune_numa::getnnue(placeThread);
    ss.local.idThread = placeThread;
    {
        lock_guard<mutex> lock(ss.mtx);
        ss.running = false;
        ss.isready = true;
        ss.cv.notify_one();
    }
    while (!smp_end) {
        {
            unique_lock<mutex> lock(ss.mtx);
            ss.cv.wait(lock, [&ss] { return ss.running; });
        }
        if (smp_end)
            return;
        ss.local.reinit(ss.localState, localNNUE);
        ss.local.mainThread = false;
        iterativeDeepening(ss.local, ss.localState, TM(0, 0), ss.relDepth);
        {
            lock_guard<mutex> lock(ss.mtx);
            ss.running = false;
            ss.cv.notify_one();
        }
    }
}

void BestMoveFinder::updatemainSS(usefull& ss, Record& oldss) {
    ss.nodes -= oldss.nodes;
    ss.tbHits -= oldss.tbHits;
    oldss.nodes = oldss.tbHits = 0;
    for (int i = 0; i < nbThreads - 1; i++) {
        oldss.nodes += helperThreads[i].local.nodes;
        oldss.tbHits += helperThreads[i].local.tbHits;
        ss.seldepth = max(ss.seldepth.load(), helperThreads[i].local.seldepth.load());
    }
    ss.nodes += oldss.nodes;
    ss.tbHits += oldss.tbHits;
}

bestMoveResponse BestMoveFinder::bestMove(GameState& state, TM tm, vector<Move> movesFromRoot,
                                          bool _verbose, vector<Move> searchmoves) {
    stop_flag--;
    globtm = tm;
    this->verbose = _verbose;
    startSearch = timeMesure::now();
    int actDepth = 0;
    for (int i = 0; i < nbThreads - 1; i++)
        helperThreads[i].localState.fromFen(state.toFen());
    PositionSnapshot snap;
    snap.save(state);
    for (Move move : movesFromRoot) {
        state.playPartialMove(move);
        for (int i = 0; i < nbThreads - 1; i++)
            helperThreads[i].localState.playPartialMove(move);
        actDepth++;
    }
    bestMoveResponse res = goState<true>(state, tm, verbose, actDepth, searchmoves);
    snap.restore(state);
    return res;
}

template <bool update>
void BestMoveFinder::print_info(Record& rec, int depth, int bestScore, string limit, int material) {
    if constexpr (update)
        updatemainSS(localSS, rec);
    i64 totNodes = localSS.nodes;
    string PV = localSS.PVprint(localSS.PVlines[0]);
    rootMove bm = localSS.rootBest;
    if (bm.tb_lowerbound_score > bestScore || bm.tb_upperbound_score < bestScore) {
        bestScore = clamp(bestScore, bm.tb_lowerbound_score, bm.tb_upperbound_score);
        limit = "";
    }
    double tcpu = getElapsedTime().count() / 1'000'000'000.0;
    printf("info depth %d seldepth %d score %s nodes %" PRId64
           " nps %d hashfull %d time %d tbhits %" PRId64 " pv %s\n",
           depth, localSS.seldepth - startRelDepth, scoreToStr(bestScore, limit, material).c_str(),
           totNodes, (int)(totNodes / tcpu), transposition.hashfull(), (int)(tcpu * 1000),
           localSS.tbHits, PV.c_str());
    fflush(stdout);
}

bestMoveResponse BestMoveFinder::iterativeDeepening(usefull& ss, GameState& state, TM tm,
                                                    int actDepth) {
    vector<depthInfo> allInfos;
    const int material = state.material();
    ss.resetLines();
    ss.rootBest = rootNullMove;
    int depthMax = maxDepth;
    if (ss.mainThread) {
        depthMax = tm.maxdepth;
    }
    Record rec{};
    const NNUE& localNNUE = prune_numa::getnnue(ss.idThread);
    int staticEval = ss.eval.getScore(state.friendlyColor(),
                                      shareds[prune_numa::getNode(ss.idThread)].correctionHistory,
                                      state, parameters, localNNUE);
    int lastScore = staticEval;
    Move ponderMove = nullMove;
    startRelDepth = actDepth - 1;
    int depth;
    string limit = "";
    for (depth = 1; depth <= depthMax && ((!stop_flag && !smp_abort) || depth == 1); depth++) {
        int deltaUp = parameters.aw_base;
        int deltaDown = parameters.aw_base;
        ss.seldepth = 0;
        if (abs(lastScore) > MAXIMUM - maxDepth)
            deltaDown = 1;
        int bestScore = -INF;
        i64 lastUsedNodes = 0;
        if (depth == 1)
            ss.let_run = true;
        do {
            int alpha = lastScore - deltaDown;
            int beta = lastScore + deltaUp;
            ss.stack[1].generator.initDangers(state);
            lastUsedNodes = ss.nodes;
            smp_abort = false;
            int newScore =
                negamax<true, true>(ss, depth * fracDepth, state, alpha, beta, actDepth, false);
            bestScore = ss.searchedMoves ? newScore : bestScore;
            lastUsedNodes = ss.nodes - lastUsedNodes;
            if (bestScore <= alpha) {
                deltaDown = max<int>(deltaDown * parameters.aw_mul, lastScore - bestScore + 1);
                limit = " upperbound";
            } else if (bestScore >= beta) {
                deltaUp = max<int>(deltaUp * parameters.aw_mul, bestScore - lastScore + 1);
                limit = " lowerbound";
                ponderMove = nullMove;
            } else {
                limit = "";
                if (ss.searchedMoves) {
                    if (ss.PVlines[0].cmove > 1)
                        ponderMove = ss.PVlines[0].argMoves[1];
                    else
                        ponderMove = nullMove;
                }
                break;
            }
            if (ss.mainThread && verbose && bestScore != -INF && !minimal &&
                getElapsedTime() > chrono::milliseconds{1000}) {
                print_info(rec, depth, bestScore, limit, material);
            }
        } while (!ss.stop(stop_flag || smp_abort));
        ss.let_run = false;
        if (bestScore != -INF) {
            lastScore = bestScore;
            if (limit == "" && ss.searchedMoves != ss.stack[1].order.nbMoves)
                limit = " lowerbound";
        } else {
            depth--;
            limit = "";
        }
        if (ss.mainThread) {
            updatemainSS(ss, rec);
            double tcpu = getElapsedTime().count() / 1'000'000'000.0;
            i64 totNodes = ss.nodes;
            double speed = 0;
            if (tcpu != 0)
                speed = totNodes / tcpu;
            if (verbose && !minimal) {
                print_info<false>(rec, depth, lastScore, limit, material);
            }
            if (!stop_flag)
                allInfos.push_back({ss.nodes, (int)(tcpu * 1000), (int)(speed), depth,
                                    ss.seldepth - startRelDepth, bestScore});
            if (tm.shouldstop_soft(totNodes, startSearch, depth, ss.bestMoveNodes, lastUsedNodes,
                                   abs(bestScore - staticEval), ss.rootBest.move, parameters,
                                   verbose))
                break;
        }
    }
    if (minimal && verbose)
        print_info(rec, depth, lastScore, limit, material);
    return make_tuple(ss.rootBest.move, ponderMove, lastScore, allInfos);
}

template <bool set>
bestMoveResponse BestMoveFinder::goState(GameState& state, TM tm, bool _verbose, int actDepth,
                                         vector<Move> searchmoves) {
    globtm = tm;
    prune_numa::bindThread(localSS.idThread);
    const NNUE& localNNUE = prune_numa::getnnue(localSS.idThread);
    if constexpr (!set)
        stop_flag = 0;
    verbose = _verbose;
    const int material = state.material();
    startSearch = timeMesure::now();
    vector<depthInfo> allInfos;
    bool inCheck;
    Order order;
    localSS.reinit(state, localNNUE);
    order.nbMoves = localSS.stack[1].generator.generateLegalMoves(state, inCheck, order.moves,
                                                                  order.dangerPositions);
    if (order.nbMoves == 0) {
        stop_flag = 1;
        int score;
        if (inCheck)
            score = MINIMUM;
        else
            score = 0;
        if (verbose)
            printf("info depth 1 seldepth 0 score %s nodes 0\n", scoreToStr(score, "", 0).c_str());
        return make_tuple(nullMove, nullMove, score, vector<depthInfo>());
    }
    this->hardBound = INT64_MAX;
    if (!searchmoves.empty()) {
        nbRootMoves = searchmoves.size();
        for (int i = 0; i < nbRootMoves; i++) {
            rootMoves[i].move = searchmoves[i];
            rootMoves[i].tb_lowerbound_score = -INF;
            rootMoves[i].tb_upperbound_score = INF;
        }
    } else {
        nbRootMoves = order.nbMoves;
        for (int i = 0; i < order.nbMoves; i++) {
            rootMoves[i].move = order.moves[i];
            rootMoves[i].tb_lowerbound_score = -INF;
            rootMoves[i].tb_upperbound_score = INF;
        }
    }
    if (tbProbe.canProbe(state, localSS.eval.getNbMan())) {
        // DTZ probe failed (no DTZ files) - try WDL-only fallback to filter
        // root moves
        int wdlFallback = tbProbe.rootFiltering(state, rootMoves, nbRootMoves);
        if (wdlFallback != TB_RESULT_INVALID) {
            if (verbose) {
                printf("info string Tablebase WDL fallback: ");
                switch (wdlFallback) {
                    case TB_RESULT_WIN:
                        printf("Win");
                        break;
                    case TB_RESULT_CURSED_WIN:
                        printf("Cursed Win");
                        break;
                    case TB_RESULT_DRAW:
                        printf("Draw");
                        break;
                    case TB_RESULT_BLESSED_LOSS:
                        printf("Blessed Loss");
                        break;
                    case TB_RESULT_LOSS:
                        printf("Loss");
                        break;
                }
                printf(" (%d moves kept)\n", nbRootMoves);
                fflush(stdout);
            }
        }
    }
    if (verbose) {
        printf("info string use a tt of %" PRId64 " entries (%" PRId64 " MB) (%" PRId64
               "B by cluster)\n",
               transposition.modulo, (u64)transposition.modulo * sizeof(Cluster) / hashMul,
               (u64)sizeof(Cluster));
    }
    if (tm.hardnodes == 1) {
        localSS.stack[0].snap.save(state);
        Move bestMove = nullMove;
        int bestScore = -INF;
        for (int idMove = 0; idMove < nbRootMoves; idMove++) {
            state.playMove(order.moves[idMove]);
            localSS.eval.playMove(localNNUE, order.moves[idMove], !state.friendlyColor(),
                                  localSS.stack[0].snap.board, state.board);
            int score = -localSS.eval.getRaw(state.friendlyColor(), localNNUE);
            if (score > bestScore) {
                bestMove = order.moves[idMove];
                bestScore = score;
            }
            localSS.eval.undoMove(localNNUE, order.moves[idMove], !state.friendlyColor(),
                                  localSS.stack[0].snap.board, state.board);
            localSS.stack[0].snap.restore(state);
        }
        printf("info depth 0 seldepth 0 score %s nodes 1 nps 0 time 0 pv %s\n",
               scoreToStr(bestScore, "", material).c_str(), bestMove.to_str().c_str());
        stop_flag = 1, printf("line %d stop=%d\n", __LINE__, stop_flag.load());
        return make_tuple(bestMove, nullMove, bestScore, vector<depthInfo>());
    }
    for (int i = 0; i < nbThreads - 1; i++) {
        helperThreads[i].launch(actDepth);
    }
    auto res = iterativeDeepening(localSS, state, tm, actDepth);
    smp_abort = true;
    for (int i = 0; i < nbThreads - 1; i++) {
        helperThreads[i].wait_thread();
    }
    smp_abort = false;
    // Safety: if search was aborted before depth 1 completed (e.g. very low
    // time), iterativeDeepening may return nullMove. Use the first legal move
    // as fallback.
    if (get<0>(res).moveInfo == nullMove.moveInfo && order.nbMoves > 0)
        get<0>(res) = order.moves[0];
    stop_flag = 1;
    return res;
}

template bestMoveResponse BestMoveFinder::goState<false>(GameState& state, TM tm, bool _verbose,
                                                         int actDepth, vector<Move> searchmoves);
template bestMoveResponse BestMoveFinder::goState<true>(GameState& state, TM tm, bool _verbose,
                                                        int actDepth, vector<Move> searchmoves);

void BestMoveFinder::aging() {
    transposition.aging();
}

int BestMoveFinder::testQuiescenceSearch(GameState& state) {
    localSS.reinit(state, globnnue);
    clock_t start = clock();
    int score = quiescenceSearch<true, false>(localSS, state, -INF, INF, 0);
    clock_t end = clock();
    double tcpu = double(end - start) / CLOCKS_PER_SEC;
    const int material = state.material();
    printf("speed: %d; Qnodes:%" PRId64 " score %s\n\n", (int)(localSS.nodes / tcpu),
           localSS.nodes.load(), scoreToStr(score, "", material).c_str());
    return 0;
}

void BestMoveFinder::clear() {
    transposition.clear();
    localSS.history.init(parameters);
    for (int i = 0; i < nbThreads - 1; i++) {
        helperThreads[i].local.history.init(parameters);
    }
    for (int idNode = 0; idNode < prune_numa::nodeCount(); idNode++) {
        shareds[idNode].correctionHistory.reset();
    }
}

void BestMoveFinder::reinit(size_t count) {
    transposition.reinit(count);
}

Perft::Perft() {}

template <bool bulk>
u64 Perft::_perft(GameState& state, u8 depth) {
    visitedNodes++;
    if (depth == 0)
        return 1;
    // u64 lastCall=tt.get_eval(state.zobristHash, depth);
    // if(lastCall != MAX_BIG)return lastCall;
    bool inCheck;
    u64 dangerPositions = 0;
    generator.initDangers(state);
    int nbMoves = generator.generateLegalMoves(state, inCheck, stack[depth], dangerPositions);
    if constexpr (bulk)
        if (depth == 1)
            return nbMoves;
    u64 count = 0;
    for (int i = 0; i < nbMoves; i++) {
        PositionSnapshot snap;
        snap.save(state);
        state.playMove(stack[depth][i]);
        u64 nbNodes = _perft<bulk>(state, depth - 1);
        snap.restore(state);
        count += nbNodes;
    }
    return count;
}
template <bool bulk>
u64 Perft::perft(GameState& state, u8 depth, bool verbose) {
    visitedNodes = 0;
    if (depth == 0)
        return 1;
    clock_t start = clock();
    bool inCheck;
    Move moves[maxMoves];
    u64 dangerPositions = 0;
    generator.initDangers(state);
    int nbMoves = generator.generateLegalMoves(state, inCheck, moves, dangerPositions);
    u64 count = 0;
    for (int i = 0; i < nbMoves; i++) {
        clock_t startMove = clock();
        u64 startVisitedNodes = count;
        PositionSnapshot snap;
        snap.save(state);
        state.playMove(moves[i]);
        u64 nbNodes = _perft<bulk>(state, depth - 1);
        snap.restore(state);
        clock_t end = clock();
        double tcpu = double(end - startMove) / CLOCKS_PER_SEC;
        count += nbNodes;
        if (verbose) {
            printf("%s: %" PRId64 " (%d/%d %.2fs => %.0f n/s)\n", moves[i].to_str().c_str(),
                   nbNodes, i + 1, nbMoves, tcpu, (count - startVisitedNodes) / tcpu);
            fflush(stdout);
        }
    }
    clock_t end = clock();
    double tcpu = double(end - start) / CLOCKS_PER_SEC;
    if (verbose) {
        printf("%.3f : %.3f nps %" PRId64 " visited nodes\n", tcpu, count / tcpu, visitedNodes);
        fflush(stdout);
    }
    return count;
}

template u64 Perft::perft<false>(GameState&, u8, bool);
template u64 Perft::perft<true>(GameState&, u8, bool);
