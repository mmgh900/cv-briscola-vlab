//
//  Author: Mahdi Gheysari
//

#include "CropSiftAnalyzer.hpp"
#include <algorithm>
#include <cctype>
#include <climits>
#include <filesystem>
#include <map>
#include <stdexcept>
namespace fs = std::filesystem;

// step1 scales every crop to 200 px wide, so we build the references at the
// same width, otherwise the descriptors are at a different scale
static const int REF_WIDTH = 200;

CropSiftAnalyzer::CropSiftAnalyzer(const std::string& referenceDir) {
    auto sift = cv::SIFT::create();
    matcher = cv::BFMatcher::create(cv::NORM_L2);

    for (const auto& entry : fs::directory_iterator(referenceDir)) {
        std::string stem = entry.path().stem().string();
        auto dash = stem.find('-');
        if (dash == std::string::npos) continue;
        ReferenceCard ref;
        try { ref.id.rank = std::stoi(stem.substr(0, dash)); } catch (...) { continue; }
        ref.id.suit = stem.substr(dash + 1);
        for (auto& c : ref.id.suit) c = (char)std::tolower((unsigned char)c);
        if (ref.id.rank < 1 || ref.id.rank > 10) continue;

        cv::Mat img = cv::imread(entry.path().string(), cv::IMREAD_COLOR);
        if (img.empty()) continue;
        if (img.cols > img.rows) cv::rotate(img, img, cv::ROTATE_90_CLOCKWISE);
        float scale = (float)REF_WIDTH / img.cols;
        cv::resize(img, img, cv::Size(), scale, scale);
        cv::Mat gray;
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
        sift->detectAndCompute(gray, cv::noArray(), ref.keypoints, ref.descriptors);
        if (!ref.descriptors.empty()) references.push_back(ref);
    }
    if (references.size() != 40)
        throw std::runtime_error("expected 40 reference cards, found " +
                                 std::to_string(references.size()));
}

std::pair<Card, double> CropSiftAnalyzer::identify(const cv::Mat& descriptors,
                                                   const std::vector<cv::KeyPoint>& keypoints,
                                                   bool useRansac) {
    Card best;
    double bestScore = 0;
    if (descriptors.empty()) return {best, 0};

    for (const auto& ref : references) {
        std::vector<std::vector<cv::DMatch>> knn;
        matcher->knnMatch(descriptors, ref.descriptors, knn, 2);

        std::vector<cv::Point2f> src, dst;
        int good = 0;
        for (const auto& m : knn)
            if (m.size() == 2 && m[0].distance < loweRatio * m[1].distance) {
                good++;
                src.push_back(keypoints[m[0].queryIdx].pt);
                dst.push_back(ref.keypoints[m[0].trainIdx].pt);
            }
        if (good < minGood) continue;

        double score = good;
        if (useRansac) {
            if (src.size() < 4) continue;
            cv::Mat inliers, H = cv::findHomography(src, dst, cv::RANSAC, 4.0, inliers);
            if (H.empty()) continue;
            int n = cv::countNonZero(inliers);
            if (n < minInliers) continue;
            score = n;
        }
        if (score > bestScore) { bestScore = score; best = ref.id; }
    }
    return {best, bestScore};
}

RoundResult CropSiftAnalyzer::analyze(const std::vector<FrameData>& frames, int roundNumber) {
    RoundResult result;
    result.round = roundNumber;

    struct Track { double score = 0; int first = INT_MAX; float cy = 0; };
    std::map<std::pair<int, std::string>, Track> played;
    std::map<std::pair<int, std::string>, double> briscolaScore;

    // step1 finds the briscola once and then copies it into every frame, so we
    // only read it on the first frame, doing it 30 times gives the same answer
    bool briscolaDone = false;

    for (const auto& frame : frames) {
        for (const auto& card : frame.detectedCards) {
            if (card.descriptors.empty()) continue;

            if (card.isBriscola) {
                if (briscolaDone) continue;
                auto [id, score] = identify(card.descriptors, card.keypoints, false);
                if (id.valid() && score > briscolaScore[{id.rank, id.suit}])
                    briscolaScore[{id.rank, id.suit}] = score;
                continue;
            }

            auto [id, score] = identify(card.descriptors, card.keypoints, true);
            if (!id.valid()) continue;
            auto& t = played[{id.rank, id.suit}];
            t.first = std::min(t.first, frame.frameNumber);
            if (score > t.score) {
                t.score = score;
                float sum = 0;
                for (const auto& p : card.originalCorners) sum += p.y;
                t.cy = sum / std::max<size_t>(card.originalCorners.size(), 1);
            }
        }
        if (!frame.detectedCards.empty()) briscolaDone = true;
    }

    std::pair<int, std::string> brisKey{0, ""};
    double brisBest = 0;
    for (const auto& [key, score] : briscolaScore)
        if (score > brisBest) { brisBest = score; brisKey = key; }
    if (brisKey.first != 0) result.briscola = {brisKey.first, brisKey.second};

    // We do NOT drop the briscola from the played cards here. Step 1 finds the
    // played cards by removing the background, and the briscola is already on
    // the table in the first frame, so it is background and never shows up as a
    // played card anyway. Dropping it only loses the round where the briscola
    // itself gets played (round 19 of game3).
    std::vector<std::pair<std::pair<int, std::string>, Track>> cards;
    for (const auto& [key, t] : played) cards.push_back({key, t});
    std::sort(cards.begin(), cards.end(),
              [](const auto& a, const auto& b) { return a.second.score > b.second.score; });
    if (cards.size() < 2) return result;

    // North sits at the top of the table and South at the bottom and they play
    // into the middle, so one card lands on each side of the middle of the
    // frame. We take the best card of each side. Comparing the two cards against
    // each other does not work: often only one card is read well and the other
    // is junk in a random place, and then the junk decides the side of the good
    // card too and we lose both instead of one.
    using Entry = std::pair<std::pair<int, std::string>, Track>;
    const float mid = frames.empty() ? 0.0f : frames[0].originalFrame.rows / 2.0f;
    const Entry* north = nullptr;
    const Entry* south = nullptr;
    for (const auto& c : cards) {
        const Entry*& slot = (c.second.cy < mid) ? north : south;
        if (!slot || c.second.score > slot->second.score) slot = &c;
    }
    if (!north || !south) {   // everything landed on one side
        north = &cards[0];
        south = &cards[1];
        if (north->second.cy > south->second.cy) std::swap(north, south);
    }

    result.north = {north->first.first, north->first.second};
    result.south = {south->first.first, south->first.second};
    result.leader = (north->second.first <= south->second.first) ? "North" : "South";
    return result;
}
