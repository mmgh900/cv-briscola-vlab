//
//  Author: Mahdi Gheysari
//

#pragma once
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "CardFeatureExtractor.hpp"
#include "RoundAnalyzer.hpp"

// Reads the card regions that step 1 cuts out, instead of searching the whole
// frame. Step 1 already gives us the sift descriptors of every region so we
// only have to match them against the 40 references.
class CropSiftAnalyzer {
public:
    CropSiftAnalyzer(const std::string& referenceDir);
    RoundResult analyze(const std::vector<FrameData>& frames, int roundNumber);

    float loweRatio = 0.75f;
    // kept low on purpose. often only one of the two played cards is clearly
    // visible and the other is half under a hand, if we are strict we lose that
    // round completely and that costs us both cards instead of one.
    int minGood = 4;
    int minInliers = 3;

private:
    struct ReferenceCard {
        Card id;
        std::vector<cv::KeyPoint> keypoints;
        cv::Mat descriptors;
    };
    std::vector<ReferenceCard> references;
    cv::Ptr<cv::BFMatcher> matcher;

    // ransac kills the false matches on the played cards, but on the briscola of
    // game4 it kills the good ones too, because six identical coins give a
    // degenerate homography. so we let the caller turn it off.
    std::pair<Card, double> identify(const cv::Mat& descriptors,
                                     const std::vector<cv::KeyPoint>& keypoints,
                                     bool useRansac);
};
