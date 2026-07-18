//
//  Author: Filippo Businaro
//
 
 
#include "CSVManager.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
namespace fs = std::filesystem;
 
std::string CSVManager::trim(const std::string& s) {
    size_t begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}
 
std::vector<std::string> CSVManager::splitLine(const std::string& line) {
    // We split by hand instead of getline because getline drops a trailing
    // empty field, so a row that ends with an empty Leader like "1,0,,0,,1,clubs,"
    // came back as 7 fields and readHands threw the whole round away. Now the
    // empty leader stays as an empty field and the round survives.
    std::vector<std::string> fields;
    std::string field;
    for (char c : line) {
        if (c == ',') { fields.push_back(trim(field)); field.clear(); }
        else field += c;
    }
    fields.push_back(trim(field));
    return fields;
}
 
std::vector<RoundResult> CSVManager::readHands(const std::string& csvPath) {
    if (!fs::exists(csvPath))
        throw std::runtime_error("CSVManager::readHands: path does not exist: " + csvPath);
    if (fs::is_directory(csvPath))
        throw std::runtime_error("CSVManager::readHands: expected a CSV file, got a directory: " + csvPath);
 
    std::ifstream in(csvPath);
    if (!in.is_open())
        throw std::runtime_error("CSVManager::readHands: cannot open " + csvPath);
 
    std::vector<RoundResult> hands;
    std::string line;
    bool firstLine = true;
    int lineNumber = 0;
    int skippedRows = 0;
 
    while (std::getline(in, line)) {
        ++lineNumber;
        if (trim(line).empty()) continue;
 
        if (firstLine) {
            // Skip the header row.
            firstLine = false;
            continue;
        }
 
        std::vector<std::string> f = splitLine(line);
        if (f.size() < 8) {
            std::cerr << "warning: CSVManager::readHands: skipping malformed row "
                      << lineNumber << " (expected 8 fields, found " << f.size()
                      << "): \"" << line << "\"" << std::endl;
            ++skippedRows;
            continue;
        }
 
        RoundResult hand;
        try {
            hand.round = std::stoi(f[0]);
            hand.north.rank = std::stoi(f[1]);
            hand.north.suit = f[2];
            hand.south.rank = std::stoi(f[3]);
            hand.south.suit = f[4];
            hand.briscola.rank = std::stoi(f[5]);
            hand.briscola.suit = f[6];
            hand.leader = f[7];
        } catch (const std::exception&) {
            std::cerr << "warning: CSVManager::readHands: skipping malformed row "
                      << lineNumber << ": \"" << line << "\"" << std::endl;
            ++skippedRows;
            continue;
        }
 
        hands.push_back(hand);
    }
 
    if (skippedRows > 0)
        std::cerr << "warning: CSVManager::readHands: skipped " << skippedRows
                  << " malformed row(s) out of " << (lineNumber - 1) << " data row(s) in "
                  << csvPath << std::endl;
 
    return hands;
}
 
void CSVManager::writeOutcomes(const std::string& csvPath, const std::vector<HandOutcome>& outcomes) {
    std::ofstream out(csvPath);
    if (!out.is_open())
        throw std::runtime_error("CSVManager::writeOutcomes: cannot create " + csvPath);
 
    out << "Round,North_Number,North_Suit,South_Number,South_Suit,"
           "Briscola_Number,Briscola_Suit,Leader,Winner,Points\n";
 
    for (const auto& o : outcomes) {
        out << o.round << ','
            << o.north.rank << ',' << o.north.suit << ','
            << o.south.rank << ',' << o.south.suit << ','
            << o.briscola.rank << ',' << o.briscola.suit << ','
            << o.leader << ','
            << o.roundWinner << ','
            << o.points << '\n';
    }
}
 
void CSVManager::writeSummaryText(const std::string& txtPath, const std::vector<HandOutcome>& outcomes) {
    std::ofstream out(txtPath);
    if (!out.is_open())
        throw std::runtime_error("CSVManager::writeSummaryText: cannot create " + txtPath);
 
    for (const auto& o : outcomes) {
        out << "Round " << o.round << '\n';
        out << "North : " << o.north.rank << " , " << o.north.suit << '\n';
        out << "South : " << o.south.rank << " , " << o.south.suit << '\n';
        out << "Briscola : " << o.briscola.rank << " , " << o.briscola.suit << '\n';
        out << "Leader : " << o.leader << '\n';
        out << "Winner : " << o.roundWinner << '\n';
        out << "Points : " << o.points << '\n';
    }
 
    out << "----\n";
 
    if (!outcomes.empty()) {
        const HandOutcome& last = outcomes.back();
        std::string matchWinner;
        if (last.northPoints > last.southPoints) matchWinner = "North";
        else if (last.southPoints > last.northPoints) matchWinner = "South";
        else matchWinner = "Pareggio";
 
        out << "Winner : " << matchWinner << '\n';
        out << "Total Points South : " << last.southPoints << '\n';
        out << "Total Points North : " << last.northPoints << '\n';
    }
}
 
