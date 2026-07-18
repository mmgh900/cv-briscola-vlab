//
//  Author: Mahdi Gheysari
//

#pragma once
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "CardFeatureExtractor.hpp"

struct Card {
    int rank = 0;
    std::string suit;
    bool valid() const { return rank >= 1 && rank <= 10 && !suit.empty(); }
};

struct RoundResult {
    int round = 0;
    Card north, south, briscola;
    std::string leader;
};

class RoundAnalyzer {
public:
    struct CardMatch {
        Card card;
        double score = 0;
        cv::Point2f center;
        std::vector<cv::Point2f> quad;
    };

    RoundAnalyzer(const std::string& referenceDir);
    RoundResult analyze(const std::vector<FrameData>& frames, int roundNumber);
    std::vector<CardMatch> matchFrame(const cv::Mat& frameBgr);

    double frameScale = 0.6;
    float loweRatio = 0.75f;
    int minGoodMatches = 6;
    int minInliers = 3;

private:
    struct ReferenceCard {
        Card id;
        std::vector<cv::KeyPoint> keypoints;
        cv::Mat descriptors;
        cv::Size size;
        cv::Mat colorHist;
    };
    std::vector<ReferenceCard> references;
    cv::Ptr<cv::SIFT> siftDetector;
    cv::Ptr<cv::BFMatcher> matcher;
    cv::Ptr<cv::CLAHE> clahe;

    bool isCardShaped(const cv::Mat& H, cv::Size refSize, double frameArea,
                      cv::Point2f& centerOut, std::vector<cv::Point2f>* quadOut);
};
