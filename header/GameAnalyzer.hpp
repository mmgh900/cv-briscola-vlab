//
//  Author: Filippo Businaro
//
//  Step 3: Game Analysis - applies the official Briscola rules to the hands
//  produced by Step 2 (RoundAnalyzer.hpp / TemplateAnalyzer.hpp).
//


#pragma once
#include <string>
#include <vector>
#include "RoundAnalyzer.hpp"

// Outcome of a single hand once the Briscola rules have been applied on top
// of the raw recognition data (RoundResult).
struct HandOutcome {
    int round = 0;
    Card north, south, briscola;
    std::string leader;          // who opened this hand ("North" or "South"), from Step 2
    std::string roundWinner;     // who took this hand ("North", "South", or "Unknown")
    int points = 0;              // points earned in THIS hand (0 if roundWinner == "Unknown")
    int northPoints = 0;         // North's running total *after* this hand
    int southPoints = 0;         // South's running total *after* this hand
    std::string leaderTillNow;   // who opens the next hand (the winner of this one)
};

// Applies the official rules of Italian Briscola to a sequence of hands:
// card point values, trick-taking comparisons, running score and leader
// progression across the whole game.
class GameAnalyzer {
public:
    GameAnalyzer() = default;

    // Point value of a single card (Asso=11, Tre=10, Re=4, Cavallo=3, Fante=2,
    // all others=0). Throws std::invalid_argument if the card is not valid().
    static int cardValue(const Card& card);

    // Trick-taking strength of a card, independent of its point value
    // (Asso strongest ... Due weakest). Higher return value wins comparisons
    // between two cards of the same suit. Throws std::invalid_argument if the
    // card is not valid().
    static int cardStrength(const Card& card);

    // Decides which of the two players takes a single hand, given the card
    // each one played, the briscola (trump) card, and who opened the hand.
    // Returns "North" or "South".
    static std::string decideHandWinner(const Card& north, const Card& south,
                                         const Card& briscola, const std::string& leader);

    // Walks the whole game hand by hand (in round order), determining the
    // winner of each one, accumulating the running score for North and
    // South, and tracking who leads the next hand. Hands with missing/invalid
    // card data are kept in the output (roundWinner = "Unknown") but do not
    // change the score or the current leader.
    std::vector<HandOutcome> analyzeGame(const std::vector<RoundResult>& hands);
};
