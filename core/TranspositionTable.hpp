#ifndef TRANSPOSITION_TABLE_HPP
#define TRANSPOSITION_TABLE_HPP
#include <climits>
#include <cstdint>
#include <vector>
#include "GameState.hpp"
const int maxAge = 0b11111;
using residualHash = uint16_t;
class __attribute__((packed)) infoScore {
   public:
    int16_t score, raw_eval;
    u8 flag;
    u8 padding;
    uint16_t depth;
    Move bestMove;
    residualHash hash;
    int typeNode() const;
    int age() const;
    void setFlag(int typeNode, int age, bool pv);
    bool tt_pv() const;
};
static_assert(sizeof(infoScore) == 12, "size of infoScore should be 12");
const int clusterByte = 64;
const int clusterSize = clusterByte / sizeof(infoScore);
const int paddingSize = clusterByte - clusterSize * sizeof(infoScore);
class Cluster {
   public:
    infoScore entries[clusterSize];
    u8 padding[paddingSize];
    infoScore& probe(residualHash hash, bool& ttHit);
    const infoScore& probe(residualHash hash, bool& ttHit) const;
    infoScore push(infoScore& entry, int curAge);
};
static_assert(sizeof(Cluster) == clusterByte, "size of cluster should be 32");

static inline pair<u64, residualHash> getIndex(const GameState& state, u64 modulo) {
    __uint128_t tHash = ((__uint128_t)state.zobristHash) * modulo;
    static const int dec = 8 * sizeof(residualHash);
    tHash >>= 64 - dec;
    return {tHash >> dec, tHash & ((1ULL << dec) - 1)};
}

const int INVALID = INT_MAX;
class transpositionTable {
   public:
    Cluster* table;
    u64 modulo;
    int rewrite = 0;
    int place = 0;
    int age;
#ifdef DATAGEN
    // Entries deeper than 5 plies overwritten since the last clear
    // getEntry falls back on them
    unordered_map<u64, infoScore> replaced;
    // Majority of lookups get nothing -> bitset uses low bits of key -> skips them without the map
    vector<bool> mayBeReplaced = vector<bool>(1 << 23);
#endif
    transpositionTable(size_t count);

    int storedScore(int alpha, int beta, const infoScore& entry, const int rootDist) const;
    infoScore& getEntry(const GameState& state, bool& ttHit);
    const infoScore& getEntry(const GameState& state, bool& ttHit) const;

    Move getMove(const infoScore& entry) const;

    void push(GameState& state, int score, u8 typeNode, Move move, uint16_t depth, int16_t raw_eval,
              bool is_pv);
    void clearRange(u64 start, u64 end);
    void prefetch(const GameState& state);
    void clear();
    void reinit(size_t count);
    void aging();
    int hashfull();
};

class perftMem {
   public:
    u64 hash;
    u64 leefs;
    u8 depth;
};
class TTperft {
   public:
    vector<perftMem> mem;
    int modulo;
    TTperft(int alloted_mem);
    void push(perftMem eval);
    int get_eval(u64 hash, int depth);
    void clear();
    void reinit(int count);
    void clearMem();
};

#endif