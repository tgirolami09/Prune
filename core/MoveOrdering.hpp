#ifndef MOVEORDERING_HPP
#define MOVEORDERING_HPP
#include "Const.hpp"
#include "GameState.hpp"
#include "Move.hpp"
#include "simd_definitions.hpp"
#include "tunables.hpp"

#ifdef DEBUG_MACRO
#include "stats_helpers.hpp"
extern StatVar<su64, maxHistory * 2, -maxHistory * 2> quiethistPreStat;
extern StatVar<su64, maxHistory, -maxHistory> capthistPreStat;
#endif

class HelpOrdering {
    Move killers[maxDepth][2];
    int history[2][64][64][2][2];
    int conthist[2][6][64][2][6][64];
    int captHist[2][nbPieces + 4][nbPieces][64];
    int& getTactIndex(const GameState& state, Move move, bool c);
    bool fastEq(Move a, Move b) const;
    void bonusMove(int depth, Move move, bool c, const GameState& state, u64 attacked);
    void malusMove(int depth, Move move, bool c, const GameState& state, u64 attacked);

   public:
    void rawQuietBonus(ExpendedMove lastmove, ExpendedMove move, bool c, u64 attacked, int bonus);
    tunables parameters;
    void init(const tunables& parameters);
    void addKiller(Move move, int depth, int relDepth, bool c, const GameState& state,
                   u64 attacked);
    bool isKiller(Move move, int relDepth) const;
    int getCaptScore(Move move, bool c, const GameState& state) const;
    template <int id>
    int getQuietScore(Move move, bool c, const GameState& state, u64 attacked) const;
    template <int id>
    int getHistoryScore(Move move, bool c, const GameState& state, u64 attacked) const;
    void updateHistory(int bonus, int& hist);
    void negUpdate(Move[maxMoves], int upto, bool c, int depth, const GameState& state,
                   u64 attacked);

    int getMoveScore(Move move, bool c, int relDepth, const GameState& state, u64 attacked) const;
};

class Order {
   public:
    Move moves[maxMoves];
    u8 moveidx[maxMoves];
    int nbMoves;
#if defined(__AVX2__)
    // +8 pour avoir la place de rajouter 8 valeurs de padding de simd
    // 32-byte aligned memory
    alignas(32) int scores[maxMoves + 8];
#elif defined(__ARM_NEON__)
    // NEON reads 4 int32 per vector, so leave 4 padding lanes for the tail
    // over-read.
    alignas(16) int scores[maxMoves + 4];
#else
    int scores[maxMoves];
#endif
    int nbPriority;
    int pointer;
    u64 dangerPositions;
    bool sorted = false;
    Order();
    void swap(int idMove1, int idMove2);
    void init(bool c, Move moveInfoPriority, const HelpOrdering& history, u8 relDepth,
              const GameState& state);
    bool compareMove(int idMove1, int idMove2);
    Move pop_max(int& flag);
};
#endif