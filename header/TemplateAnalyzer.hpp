//
//  Author: Mahdi Gheysari
//

#pragma once
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "CardFeatureExtractor.hpp"
#include "RoundAnalyzer.hpp"

class TemplateAnalyzer {
public:
    TemplateAnalyzer(const std::string& referenceDir);
    RoundResult analyze(const std::vector<FrameData>& frames, int roundNumber);

    // these are public because the figures of the report use them to show the
    // steps, the mask and the cards we cut out
    cv::Mat buildMask(const cv::Mat& frameBgr);
    std::vector<cv::RotatedRect> segmentCards(const cv::Mat& frameBgr);
    std::pair<Card, double> identifyCard(const cv::Mat& cropBgr);
    cv::Mat rectify(const cv::Mat& frameBgr, const cv::RotatedRect& rect);
    const cv::Mat& referenceImage(const Card& card) const;

    double minScore = 0.24;

private:
    struct ReferenceCard {
        Card id;
        cv::Mat gray;
        cv::Mat colorHist;
    };
    std::vector<ReferenceCard> references;
    static const int REF_WIDTH = 180;
};
