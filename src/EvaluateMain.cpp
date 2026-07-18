//
//  Author: Mahdi Gheysari
//

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Row {
    int round = 0;
    std::string northNum, northSuit, southNum, southSuit, brisNum, brisSuit;
    std::string leader, winner;
    int points = 0;
    bool ok = false;
};

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string normPlayer(std::string s) {
    s = trim(s);
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    if (s == "sud") return "south";
    if (s == "nord") return "north";
    return s;
}

std::vector<Row> readCsv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<Row> rows;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (trim(line).empty()) continue;
        std::vector<std::string> f;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) f.push_back(trim(cell));
        if (f.size() < 10) continue;
        Row r;
        try {
            r.round = std::stoi(f[0]);
            r.points = f[9].empty() ? 0 : std::stoi(f[9]);
        } catch (...) { continue; }
        r.northNum = f[1]; r.northSuit = f[2];
        r.southNum = f[3]; r.southSuit = f[4];
        r.brisNum  = f[5]; r.brisSuit  = f[6];
        r.leader = normPlayer(f[7]);
        r.winner = normPlayer(f[8]);
        r.ok = true;
        rows.push_back(r);
    }
    return rows;
}

bool sameCard(const std::string& n1, const std::string& s1,
              const std::string& n2, const std::string& s2) {
    return n1 == n2 && s1 == s2;
}

}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: evaluate <predicted.csv> <groundtruth.csv>\n";
        return 1;
    }
    try {
        auto pred = readCsv(argv[1]);
        auto gt   = readCsv(argv[2]);
        if (pred.size() != gt.size())
            std::cerr << "warning: " << pred.size() << " predicted rounds vs "
                      << gt.size() << " in the ground truth\n";

        int cardsOk = 0, playersOk = 0;
        int predNorth = 0, predSouth = 0, gtNorth = 0, gtSouth = 0;

        for (const auto& g : gt) {
            const Row* p = nullptr;
            for (const auto& q : pred) if (q.round == g.round) { p = &q; break; }

            if (g.winner == "north") gtNorth += g.points; else gtSouth += g.points;
            if (!p) continue;
            if (p->winner == "north") predNorth += p->points; else predSouth += p->points;

            if (sameCard(p->northNum, p->northSuit, g.northNum, g.northSuit)) cardsOk++;
            if (sameCard(p->southNum, p->southSuit, g.southNum, g.southSuit)) cardsOk++;
            if (p->leader == g.leader) playersOk++;
            if (p->winner == g.winner) playersOk++;
        }

        std::string bn, bs;
        {
            std::vector<std::pair<std::string, int>> votes;
            for (const auto& p : pred) {
                std::string key = p.brisNum + "-" + p.brisSuit;
                bool found = false;
                for (auto& v : votes) if (v.first == key) { v.second++; found = true; break; }
                if (!found) votes.push_back({key, 1});
            }
            int best = 0;
            std::string bestKey;
            for (const auto& v : votes) if (v.second > best) { best = v.second; bestKey = v.first; }
            size_t dash = bestKey.find('-');
            if (dash != std::string::npos) { bn = bestKey.substr(0, dash); bs = bestKey.substr(dash + 1); }
        }
        int briscolaOk = (!gt.empty() && sameCard(bn, bs, gt[0].brisNum, gt[0].brisSuit)) ? 1 : 0;

        std::string predWinner = predNorth > predSouth ? "north" : (predSouth > predNorth ? "south" : "draw");
        std::string gtWinner   = gtNorth   > gtSouth   ? "north" : (gtSouth   > gtNorth   ? "south" : "draw");
        int resultOk = 0;
        if (predWinner == gtWinner) resultOk++;
        if (predNorth == gtNorth)   resultOk++;
        if (predSouth == gtSouth)   resultOk++;

        int cardTotal = (int)gt.size() * 2;
        int playerTotal = (int)gt.size() * 2;
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "A_card     = " << cardsOk << "/" << cardTotal
                  << " = " << (cardTotal ? (double)cardsOk / cardTotal : 0) << "\n";
        std::cout << "A_player   = " << playersOk << "/" << playerTotal
                  << " = " << (playerTotal ? (double)playersOk / playerTotal : 0) << "\n";
        std::cout << "A_briscola = " << briscolaOk << "/1"
                  << "   (we said " << bn << "-" << bs
                  << ", truth " << gt[0].brisNum << "-" << gt[0].brisSuit << ")\n";
        std::cout << "A_result   = " << resultOk << "/3 = " << (double)resultOk / 3.0
                  << "   (we said North " << predNorth << " South " << predSouth
                  << ", truth North " << gtNorth << " South " << gtSouth << ")\n";
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
