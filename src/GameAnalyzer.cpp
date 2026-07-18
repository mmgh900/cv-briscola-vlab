//
//  Author: Businaro Filippo
//


#include "GameAnalyzer.hpp"
#include <stdexcept>

int GameAnalyzer::cardValue(const Card& card) {
    if (!card.valid()) throw std::invalid_argument("GameAnalyzer::cardValue: invalid card");
    switch (card.rank) {
        case 1:  return 11; // Asso
        case 3:  return 10; // Tre
        case 10: return 4;  // Re
        case 9:  return 3;  // Cavallo
        case 8:  return 2;  // Fante
        default: return 0;  // Due, Quattro, Cinque, Sei, Sette
    }
}

int GameAnalyzer::cardStrength(const Card& card) {
    if (!card.valid()) throw std::invalid_argument("GameAnalyzer::cardStrength: invalid card");
    switch (card.rank) {
        case 1:  return 10; // Asso     (strongest)
        case 3:  return 9;  // Tre
        case 10: return 8;  // Re
        case 9:  return 7;  // Cavallo
        case 8:  return 6;  // Fante
        case 7:  return 5;  // Sette
        case 6:  return 4;  // Sei
        case 5:  return 3;  // Cinque
        case 4:  return 2;  // Quattro
        case 2:  return 1;  // Due      (weakest)
        default: throw std::invalid_argument("GameAnalyzer::cardStrength: unknown rank");
    }
}

std::string GameAnalyzer::decideHandWinner(const Card& north, const Card& south,
                                            const Card& briscola, const std::string& leader) {
    if (!north.valid() || !south.valid())
        throw std::invalid_argument("GameAnalyzer::decideHandWinner: invalid card(s)");

    bool northIsBriscola = briscola.valid() && north.suit == briscola.suit;
    bool southIsBriscola = briscola.valid() && south.suit == briscola.suit;

    // If only one of the two plyers played briscola
    // that player automatically takes the hand.
    if (northIsBriscola && !southIsBriscola) return "North";
    if (southIsBriscola && !northIsBriscola) return "South";

    // else if both player played briscola the player with the stronger one wins
    if (northIsBriscola && southIsBriscola)
        return cardStrength(north) >= cardStrength(south) ? "North" : "South";

    // else if noone played briscola there are two options
    if (north.suit == south.suit)
        // the two players played the same suit so the stronger one wins
        return cardStrength(north) >= cardStrength(south) ? "North" : "South";

    // the two players played different suits
    // the one that played first win
    return leader;
}

std::vector<HandOutcome> GameAnalyzer::analyzeGame(const std::vector<RoundResult>& hands) {
    std::vector<HandOutcome> outcomes;
    outcomes.reserve(hands.size());

    int northTotal = 0;
    int southTotal = 0;
    std::string currentLeader = hands.empty() ? "North" : hands.front().leader;

    for (const auto& hand : hands) {
        HandOutcome outcome;
        outcome.round = hand.round;
        outcome.north = hand.north;
        outcome.south = hand.south;
        outcome.briscola = hand.briscola;
        outcome.leader = hand.leader;

        if (hand.north.valid() && hand.south.valid()) {
            std::string winner = decideHandWinner(hand.north, hand.south, hand.briscola, hand.leader);
            int handPoints = cardValue(hand.north) + cardValue(hand.south);

            if (winner == "North") northTotal += handPoints;
            else                    southTotal += handPoints;

            currentLeader = winner;
            outcome.roundWinner = winner;
            outcome.points = handPoints;
        } else {
            // invalid recognition data for this hand, report it but
            // leave the running score and the current leader like they are
            outcome.roundWinner = "Unknown";
            outcome.points = 0;
        }

        outcome.northPoints = northTotal;
        outcome.southPoints = southTotal;
        outcome.leaderTillNow = currentLeader;

        outcomes.push_back(outcome);
    }

    return outcomes;
}
