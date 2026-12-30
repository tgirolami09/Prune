int nbThreads = 1;
bool DEBUG = false;
bool isdfrc = true;
#define DATAGEN  // disable material scaling for example
#include <omp.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <vector>
#include "BestMoveFinder.hpp"
#include "GameState.hpp"
#include "LegalMoveGenerator.hpp"
#include "TranspositionTable.hpp"
#include "numa.hpp"
#include "sydutil.hpp"
#include "viriformatUtil.hpp"
// #define DEBUG
using namespace std;
const int alloted_space = 16 * 1024 * 1024;

string secondsToStr(u64 s) {
    string res = "";
    if (s >= 60) {
        u64 m = s / 60;
        s %= 60;
        if (m >= 60) {
            u64 h = m / 60;
            m %= 60;
            if (h >= 24) {
                u64 d = h / 24;
                h %= 24;
                res += to_string(d) + "d ";
            }
            res += to_string(h) + "h ";
        }
        res += to_string(m) + "m ";
    }
    res += to_string(s) + "s ";
    return res;
}

class threadHelper {
   public:
    BestMoveFinder player0;
    BestMoveFinder player1;
    LegalMoveGenerator generator;
    GameState state;
    GamePlayed game;
    Move legalMoves[maxMoves];
    int idThread;
    int phase;
    threadHelper(int _idThread)
        : player0(alloted_space, _idThread),
          player1(alloted_space, _idThread),
          idThread(_idThread) {}
    void init(string fen) {
        player0.clear();
        player1.clear();
        game.startPos.fromFen(fen);
        state.fromFen(fen);
        phase = countbit(state.board.pieces[Pawn] | state.board.pieces[Rook] |
                         state.board.pieces[Queen]) *
                2;
        phase += countbit(state.board.pieces[Bishop] | state.board.pieces[Knight]);
        game.clear();
    }
    void playMove(Move move) {
        ExpendedMove emove = state.playMove(move);
        if (emove.capture != Void) {
            phase -= (emove.capture != Bishop && emove.capture != Knight) + 1;
        }
        if (move.promotion() == Knight || move.promotion() == Bishop)
            phase -= 1;
    }
    BestMoveFinder& getPlayer() {
        if (state.friendlyColor() == White)
            return player0;
        else
            return player1;
    }
    bestMoveResponse getEval(TM tm) {
        return getPlayer().goState<false>(state, tm, false, game.game.size());
    }
    void reset(string fen) {
        state.fromFen(fen);
        phase = countbit(state.board.pieces[Pawn] | state.board.pieces[Rook] |
                         state.board.pieces[Queen]) *
                2;
        phase += countbit(state.board.pieces[Bishop] | state.board.pieces[Knight]);
        game.game.clear();
    }
};
const int nbRandomMove = 8;

u64 genRandom64(u64& state) {
    u64 z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

bool moveRandom(threadHelper* state, int id) {
    bool inCheck;
    u64 dngpos;
    u64 s(state->state.zobristHash ^ id);
    for (int i = 0; i < nbRandomMove; i++) {
        state->generator.initDangers(state->state);
        int nbMoves = state->generator.generateLegalMoves(state->state, inCheck, state->legalMoves,
                                                          dngpos, false);
        if (nbMoves == 0)
            return true;
        int idMove = nbMoves * (__uint128_t)genRandom64(s) >> 64;
        state->playMove(state->legalMoves[idMove]);
        MoveInfo curProc;
        curProc.move = state->legalMoves[idMove];
        curProc.score = 0;
        state->game.game.push_back(curProc);
    }
    return false;
}

int main(int argc, char** argv) {
    prune_numa::init();
    ifstream file(argv[1]);
    vector<string> fens;
    string curFen;
    u64 globseed = time(NULL);
    printf("%llu\n", (unsigned long long)globseed);
    int limitNodes;
    if (argc > 3)
        limitNodes = atoi(argv[3]);
    else
        limitNodes = 200000;
    while (getline(file, curFen))
        fens.push_back(curFen);
    int sizeGame = fens.size();
    if (argc > 4)
        sizeGame = atoi(argv[4]);
    u64 gamesMade = 0;
    auto start = chrono::high_resolution_clock::now();
    int lastGamesMade = 0;
    int realThread;
#ifndef NOTHREAD
#pragma omp parallel
#pragma omp single
#endif
    realThread = min(omp_get_num_threads(), sizeGame);
    if (argc > 5)
        realThread = atoi(argv[5]);
    // globnnue = NNUE(argv[2]);
    u64 nodesSearched = 0;
#ifndef NOTHREAD
#pragma omp parallel for shared(gamesMade, lastGamesMade, nodesSearched)
#endif
    for (int idThread = 0; idThread < realThread; idThread++) {
        int startReg = sizeGame * idThread / realThread;
        string nameDataFile = string("data") + to_string(idThread) + string(".out");
        ifstream infile(nameDataFile);
        int idFenTried = 0;
        if (infile.is_open()) {
            int pointer = 0;
            int fileSize = filesystem::file_size(nameDataFile);
            int nbGames = 0;
            int totalMoves = 0;
            while (pointer < fileSize) {
                pointer += GamePlayed::headerSize;
                nbGames++;
                assert(pointer < fileSize);
                uint32_t bytes = 0;
                infile.seekg(pointer);
                do {
                    infile.read(reinterpret_cast<char*>(&bytes), sizeof(bytes));
                    totalMoves += bytes != 0;
                    pointer += 4;
                } while (bytes);
            }
            printf("file %d finding %d games (%d moves in total) delta %d\n", idThread, nbGames,
                   totalMoves, pointer - fileSize);
            startReg += nbGames;
            idFenTried += nbGames;
#ifndef NOTHREAD
#pragma omp atomic update
#endif
            lastGamesMade += nbGames;
        }
        int endReg = sizeGame * (idThread + 1) / realThread;
        unique_ptr<threadHelper> state = make_unique<threadHelper>(idThread);
        FILE* fptr;
        fptr = fopen(nameDataFile.c_str(), "ab");
        FILE* fsyd = fopen((nameDataFile + "syd").c_str(), "ab");
        for (int i = startReg; i < endReg; i++) {
            const TM tm = [&]() {
                TM _tm(0, White);
                _tm.softnodes = limitNodes;
                _tm.hardnodes = limitNodes * 1000;
                _tm.init();
                return _tm;
            }();
            // printf("begin thread %d loop %d\n", omp_get_thread_num(), i);
            int nbTry = 0;
            state->init(fens[i % fens.size()]);
            idFenTried++;
            while (moveRandom(&*state, (idFenTried + idThread + (nbTry++)) ^ globseed) ||
                   abs(get<2>(state->getEval(tm))) > 500) {
                state->reset(fens[i % fens.size()]);
            }
            vector<vector<node>> nodetable(state->player0.transposition.modulo);
            auto [idxroot, remroot] = getIndex(state->state, nodetable.size());
            unique_ptr<GameState> realstartpos = make_unique<GameState>(state->state);
            {
                node curnode(state->state.zobristHash);
                nodetable[idxroot].push_back(curnode);
            }
            int result = 1;  // 0 black win 1 draw 2 white win
            u64 dngpos;
            u64 localNodes = 0;
            int curage = 0;
            Link lastlink{(uint32_t)idxroot, 0, nullMove};
            do {
                bestMoveResponse res;
                res = state->getEval(tm);
                vector<depthInfo> infos = get<3>(res);
                if (!infos.empty())
                    localNodes += infos.back().node;
                int score = get<2>(res);
                Move curMove = get<0>(res);
                auto [idx, rem] = getIndex(state->state, nodetable.size());
                bool found = false;
                bool ttHit = false;
                const BestMoveFinder& player = state->getPlayer();
                state->getPlayer().transposition.aging();
                auto entry = player.transposition.getEntry(state->state, ttHit);
                if (!ttHit)
                    entry = infoScore{(int16_t)score,
                                      0,
                                      3 - Bound::Exact,
                                      0,
                                      (uint16_t)(infos.size() * fracDepth),
                                      curMove,
                                      rem};

                vector<Move> legalMoves(maxMoves);
                int _nbMoves;
                {
                    LegalMoveGenerator generator;
                    bool inCheck;
                    u64 dangerPositions;
                    generator.initDangers(state->state);
                    _nbMoves = generator.generateLegalMoves(state->state, inCheck, &legalMoves[0],
                                                            dangerPositions);
                }
                for (uint32_t bucketidx = 0; bucketidx < nodetable[idx].size(); bucketidx++) {
                    auto& possnode = nodetable[idx][bucketidx];
                    if (possnode.hash == state->state.zobristHash) {
                        found = true;
                        // printf("from position %s bm %s\n", state->state.toFen().c_str(),
                        // curMove.to_str().c_str()); printf("age=%d stocking to tree\n", curage);
                        Link l{(uint32_t)idx, bucketidx, nullMove};
                        lastlink = l;
                        int nbNew = 0;
                        possnode.update(entry);
                        possnode.age = curage;
                        totree(state->state, player.transposition, l, nodetable, curage++, nbNew,
                               legalMoves, _nbMoves);
                        // printf("added %d new positions\n", nbNew);
                        break;
                    }
                }
                if (!found) {
                    assert(curage != 0);
                    Link newlink{(uint32_t)idx, (uint32_t)nodetable[idx].size(),
                                 state->state.getLastMove().move};
                    assert(newlink.mv != nullMove);
                    node newnode(entry, state->state.zobristHash);
                    newnode.age = curage;
                    nodetable[lastlink.hashidx][lastlink.bucketidx].childs.push_back(newlink);
                    nodetable[idx].push_back(newnode);
                    int nbNew = 0;
                    totree(state->state, player.transposition, newlink, nodetable, curage++, nbNew,
                           legalMoves, _nbMoves);
                    lastlink = newlink;
                }
                if (curMove.moveInfo == nullMove.moveInfo) {
                    if (score == 0)
                        break;
                    if (score == -INF) {
                        result = (state->state.enemyColor() == White) * 2;
                        break;
                    }
                    printf("score: %d fen: %s\n", get<2>(res), state->state.toFen().c_str());
                    assert(false);
                }
                if (abs(score) > MAXIMUM - maxDepth) {
                    result = (score > 0) * 2;
                    if (state->state.friendlyColor() == Black)
                        result = 2 - result;
                    break;
                }
                MoveInfo curProc;
                curProc.move = curMove;
                curProc.score = state->state.friendlyColor() == Black ? -score : score;
                state->playMove(curMove);
                if (state->state.threefold()) {
                    result = 1;
                    break;
                }
                state->game.game.push_back(curProc);
                bool inCheck;
                state->generator.initDangers(state->state);
                int nbMoves = state->generator.generateLegalMoves(state->state, inCheck,
                                                                  state->legalMoves, dngpos, false);
                if (nbMoves == 0) {
                    if (inCheck) {
                        if (score == 0)
                            printf("\n%s\n", state->state.toFen().c_str());
                        result = (state->state.enemyColor() == White) * 2;
                    } else
                        result = 1;
                    break;
                }
                if (state->phase <= 1)
                    break;
            } while (state->state.rule50_count() < 100);
            state->game.result = result;
            state->game.dump(fptr);
            fflush(fptr);
            vector<uint8_t> buffer;
            nodetable[idxroot][0].writeroot(buffer, *realstartpos, nodetable);
            unsigned int size = buffer.size();
            fwrite(&size, sizeof(size), 1, fsyd);
            fwrite(&buffer[0], 1, buffer.size(), fsyd);
            fflush(fsyd);
#ifndef NOTHREAD
#pragma omp atomic update
#endif
            gamesMade++;
#ifndef NOTHREAD
#pragma omp atomic update
#endif
            nodesSearched += localNodes;
            int totGamesMade = lastGamesMade + gamesMade;
            struct winsize w;
            ioctl(STDOUT_FILENO, TIOCGWINSZ, &w);
            auto end = chrono::high_resolution_clock::now();
            u64 duration = chrono::duration_cast<chrono::milliseconds>(end - start).count();
            string unit;
            int speed;
            u64 nps = nodesSearched * 1000 / duration / realThread;
            if (duration > gamesMade * 1000) {
                unit = "s/g";
                speed = duration * 100 / (gamesMade * 1000);
            } else {
                speed = gamesMade * 1000 * 100 / duration;
                unit = "g/s";
            }
            string remaindTime = secondsToStr(duration * (sizeGame - totGamesMade) /
                                              (gamesMade * 1000));  // in seconds
            int percent = 1000 * totGamesMade / sizeGame;
            string printed = to_string(percent / 10) + string(".") + to_string(percent % 10);
            printed += "% (";
            printed += to_string(totGamesMade) + string("/") + to_string(sizeGame) + " in ";
            printed += to_string(duration / 1000.0) + "s) " + remaindTime + " ";
            printed += to_string(speed / 100);
            if (speed % 100 >= 10)
                printed += string(".") + to_string(speed % 100);
            else
                printed += string(".0") + to_string(speed % 100);
            printed += unit + " " + to_string(nps) + "npst [";
            int percentWind = (w.ws_col - printed.size() - 1) * totGamesMade * 10 / sizeGame;
            printed += string(percentWind / 10, '#');
            if (totGamesMade != sizeGame) {
                printed += to_string(percentWind % 10);
                printed += string((w.ws_col - printed.size() - 1), ' ');
            }
            printed += "]";
#ifndef NOTHREAD
#pragma omp critical
#endif
            {
                printf("%s\r", printed.c_str());
                fflush(stdout);
            }
        }
        fclose(fptr);
        fclose(fsyd);
    }
    printf("\n");
    clear_table();
}