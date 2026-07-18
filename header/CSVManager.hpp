//
//  Author: Filippo Businaro
//
//  Step 3: CSV I/O for the game analysis - reads the Step 2 output and
//  writes it back out with the columns added by GameAnalyzer.
//


#pragma once
#include <string>
#include <vector>
#include "RoundAnalyzer.hpp"
#include "GameAnalyzer.hpp"

// Reads/writes the CSV files used by Step 3. Kept independent from
// GameAnalyzer's rules: this class only knows about file format, not about
// Briscola itself.
class CSVManager {
public:
    // Reads the Step 2 CSV:
    //   Round,North_Number,North_Suit,South_Number,South_Suit,
    //   Briscola_Number,Briscola_Suit,Leader
    // and returns one RoundResult per well-formed data row, in file order.
    // Rows with the wrong number of fields or non-numeric Round/rank values
    // are reported on stderr and skipped rather than aborting the whole read
    // (Step 2's recognition can occasionally miss a card). Throws
    // std::runtime_error only if the file itself cannot be opened.
    static std::vector<RoundResult> readHands(const std::string& csvPath);

    // Writes the Step 3 CSV: every original column plus
    //   Winner,Points
    // (Winner = who took the hand, Points = points earned in that hand).
    // Throws std::runtime_error if the file cannot be created.
    static void writeOutcomes(const std::string& csvPath, const std::vector<HandOutcome>& outcomes);

    // Writes the human-readable match report (one block per round, followed
    // by the final score) to a .txt file instead of printing it to the
    // terminal. Throws std::runtime_error if the file cannot be created.
    static void writeSummaryText(const std::string& txtPath, const std::vector<HandOutcome>& outcomes);

private:
    static std::vector<std::string> splitLine(const std::string& line);
    static std::string trim(const std::string& s);
};
