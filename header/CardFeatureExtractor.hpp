//
//  Author: Riccardo Pesce
//

#pragma once
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>

// A single detected card region on a frame, before feature extraction.
// Used internally by segmentCards() to describe where a card was found and its (possibly rotated) outline
struct CardRegion {
    std::vector<cv::Point2f> corners;  // 4 corners of the region, in full-frame pixel coordinates
    cv::Rect boundingBox;              // axis-aligned bounding box of corners, used for cropping
};

// Output for one detected card: where it is,
// a straightened crop of it, and its SIFT features. One instance is produced
// per detected card per sampled frame - both for played cards (from
// segmentCards) and for the briscola candidates (from extractBriscola).
struct CardFeatures {
    std::vector<cv::Point2f> originalCorners; // 4 corners in full-frame pixel coordinates
    cv::Mat warpedImage;                      // straight crop of the card, resized to a fixed
                                              // width (200px) so SIFT scale is comparable
                                              // across cards/frames/clips
    std::vector<cv::KeyPoint> keypoints;      // SIFT keypoints found on warpedImage
    cv::Mat descriptors;                      // SIFT descriptors, one row per keypoint
    double detectionScore = 0.0;              // fill ratio of the detected ink/card region;
                                              // used to rank briscola candidates during
                                              // startup (see processVideo). Not meaningful
                                              // for played cards.
    bool isBriscola = false;                  // true for the briscola card, false for a
                                              // played card - lets downstream code (and the
                                              // debug overlay in main.cpp) tell them apart
};

// All detected cards for a single sampled frame of the video, plus the frame
// itself (kept for debug display / downstream use).
struct FrameData {
    int frameNumber;
    cv::Mat originalFrame;
    std::vector<CardFeatures> detectedCards;
};

// Step 1 of the pipeline: reads a Briscola video and, for a sample of frames,
// finds every card visible on the table (both played cards and the static
// briscola) and extracts SIFT features for each one, ready for Step 2 to
// recognize which physical card each detection corresponds to.
class CardFeatureExtractor {
public:
    CardFeatureExtractor();

    // Reads the whole video and returns one FrameData per sampled frame.
    std::vector<FrameData> processVideo(const std::string& videoPath);

private:
    cv::Ptr<cv::SIFT> siftDetector;

    // Locates the static briscola card in a given (background) frame. Run
    // only during the initial startup buffer in processVideo(), since the
    // briscola never moves and is otherwise indistinguishable from the
    // locked background.
    CardFeatures extractBriscola(const cv::Mat& frame0);

    // Runs card segmentation on one frame, crops + extracts SIFT features
    // for every detected card, and packages the result as a FrameData.
    FrameData processSingleFrame(const cv::Mat& frame, const cv::Mat& frame0, int frameNumber);

    // Finds played cards in currentFrame by comparing it against the locked
    // background frame0 (Lab-space color distance), returning their regions
    // (not yet cropped or feature-extracted).
    std::vector<CardRegion> segmentCards(const cv::Mat& currentFrame, const cv::Mat& frame0);
    
    // Runs SIFT on a card crop, filling in keypoints and descriptors.
    void extractFeatures(const cv::Mat& image, std::vector<cv::KeyPoint>& keypoints, cv::Mat& descriptors);
};