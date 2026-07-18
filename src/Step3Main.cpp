//
//  Author: Businaro Filippo
//


#include <iomanip>
#include <iostream>
#include "CSVManager.hpp"
#include "GameAnalyzer.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: step3 <step2_hands.csv> <out.csv> <out.txt>\n";
        return 1;
    }

    const std::string inputCsv = argv[1];
    const std::string outputCsv = argv[2];
    const std::string outputTxt = argv[3];

    try {
        // Read the hands.csv produced by step 2
        std::vector<RoundResult> hands = CSVManager::readHands(inputCsv);
        if (hands.empty()) {
            std::cerr << "no hands found in " << inputCsv << std::endl;
            return 1;
        }

        // Apply briscola's rules
        GameAnalyzer analyzer;
        std::vector<HandOutcome> outcomes = analyzer.analyzeGame(hands);

        // Write the match outcomes
        CSVManager::writeOutcomes(outputCsv, outcomes);
        std::cout << "wrote " << outputCsv << std::endl;

        // Write the match report (per-round breakdown + final score)
        CSVManager::writeSummaryText(outputTxt, outcomes);
        std::cout << "wrote " << outputTxt << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
