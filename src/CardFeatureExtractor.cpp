//
//  Author: Riccardo Pesce
//


#include "CardFeatureExtractor.hpp"
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <iostream>

CardFeatureExtractor::CardFeatureExtractor() {
    siftDetector = cv::SIFT::create();
}

std::vector<FrameData> CardFeatureExtractor::processVideo(const std::string& videoPath) {
    cv::VideoCapture cap(videoPath);
    if (!cap.isOpened()) {
        throw std::runtime_error("Cannot open video: " + videoPath);
    }

    // INLINE HELPER: normalize orientation then force shorter side to 1080.
    // The clips are stored landscape with a rotation flag, and some OpenCV
    // builds apply it (portrait) while others do not (landscape). We rotate to
    // portrait ourselves so every machine sees the same frame and the constants
    // below are consistent.
    auto standardizeFrame = [](cv::Mat& f) {
        if (f.cols > f.rows) cv::rotate(f, f, cv::ROTATE_90_CLOCKWISE);
        int shorterSide = std::min(f.cols, f.rows);
        if (shorterSide != 1080) {
            double scale = 1080.0 / shorterSide;
            cv::resize(f, f, cv::Size(), scale, scale, cv::INTER_LINEAR);
        }
    };

    std::vector<FrameData> allFramesData;
    
    // 1. Buffer the first 10 frames
    int initFramesCount = 10;
    std::vector<cv::Mat> startFrames;
    cv::Mat tempFrame;
    for (int i = 0; i < initFramesCount; i++) {
        if (cap.read(tempFrame)) {
            standardizeFrame(tempFrame); // Resize the background frames
            startFrames.push_back(tempFrame.clone());
        }
    }
    
    if (startFrames.size() < 2) return allFramesData;

    // 2. Define masterBackground
    cv::Mat masterBackground;
    cv::addWeighted(startFrames[0], 0.5, startFrames[1], 0.5, 0.0, masterBackground);
    cv::GaussianBlur(masterBackground, masterBackground, cv::Size(5, 5), 0);

    // 3. Iterative Briscola Detection (Does not alter the master background)
    std::vector<CardFeatures> briscolaCandidates;
    
    for (size_t i = 0; i < startFrames.size() - 1; i++) {
        cv::Mat averagedPair;
        cv::addWeighted(startFrames[i], 0.5, startFrames[i+1], 0.5, 0.0, averagedPair);
        
        CardFeatures candidate = extractBriscola(averagedPair);
        
        if (candidate.detectionScore > 0.15) { 
            briscolaCandidates.push_back(candidate);
        }
    }

    // Sort descending by score and keep the Top K
    std::sort(briscolaCandidates.begin(), briscolaCandidates.end(), 
        [](const CardFeatures& a, const CardFeatures& b) {
            return a.detectionScore > b.detectionScore;
        });

    int k = 4;
    int limit = std::min(k, (int)briscolaCandidates.size());
    std::vector<CardFeatures> topBriscolas(briscolaCandidates.begin(), briscolaCandidates.begin() + limit);

    // 4. Resume standard processing using strictly the masterBackground
    cv::Mat frame;
    int frameCount = startFrames.size();
    int nframes = 10;

    while (true) {
        // Cheaply skip nframes-1 frames
        bool eof = false;
        for (int skip = 0; skip < nframes - 1; ++skip) {
            if (!cap.grab()) { eof = true; break; }
            frameCount++;
        }
        if (eof || !cap.read(frame)) break; 
        
        frameCount++;
        
        // Now you are on the nframe-th frame, and you only decoded this ONE frame into RAM
        standardizeFrame(frame); 
        FrameData data = processSingleFrame(frame, masterBackground, frameCount);
        for (auto b : topBriscolas) { // copy, not reference: isBriscola is per-frame display state
            if (!b.keypoints.empty()) {
                b.isBriscola = true;
                data.detectedCards.push_back(b);
            }
        }
        
        allFramesData.push_back(data);
    }
    
    return allFramesData;
}

CardFeatures CardFeatureExtractor::extractBriscola(const cv::Mat& frame0) {
    CardFeatures briscola;

    // 1. Center ROI crop: the briscola is near the middle of the table, and
    // this removes the deck/discard piles at the frame edges. The frame is
    // portrait 1080x1920 here, and the briscola is not in the same spot in every
    // game, so we keep a wide band across the middle instead of a tight box. The
    // ink mask below only fires on strong colour so the extra area is safe.
    int roiWidth = (int)(frame0.cols * 0.70);   // 756 on a 1080-wide frame
    int roiHeight = (int)(frame0.rows * 0.30);  // 576 on a 1920-tall frame
    int startX = (frame0.cols - roiWidth) / 2;
    int startY = (frame0.rows - roiHeight) / 2;
    cv::Rect centerROI(startX, startY, roiWidth, roiHeight);
    cv::Mat croppedFrame = frame0(centerROI);

    cv::Mat blurred;
    cv::GaussianBlur(croppedFrame, blurred, cv::Size(5, 5), 0);

    // 2. Ink color mask (red / yellow / blue at high saturation) (tries to avoid skin color).
    cv::Mat hsv, mask, tempMask;
    cv::cvtColor(blurred, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0, 160, 100), cv::Scalar(15, 255, 255),  mask);     // Red 1
    cv::inRange(hsv, cv::Scalar(165, 160, 100), cv::Scalar(180, 255, 255), tempMask); // Red 2
    mask |= tempMask;
    cv::inRange(hsv, cv::Scalar(15, 160, 100), cv::Scalar(35, 255, 255),  tempMask); // Yellow
    mask |= tempMask;
    cv::inRange(hsv, cv::Scalar(90, 160, 100), cv::Scalar(130, 255, 255), tempMask); // Blue
    mask |= tempMask;

    cv::Mat rawMask;
    mask.copyTo(rawMask);

    cv::Mat kernelClose = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(11, 11));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernelClose);
    cv::Mat kernelOpen = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernelOpen);

    // DEBUG: Show the ink mask
    // cv::namedWindow("[Briscola] ink mask", cv::WINDOW_NORMAL); cv::imshow("[Briscola] ink mask", mask); //debug

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    // 3. Pick the single best ink blob by area (original logic). detectionScore
    // is the fillRatio (0..1), which is what processVideo's gate (>0.15) and
    // top-K ranking expect
    double totalScreenArea = frame0.cols * frame0.rows;
    double minValidArea = totalScreenArea * 0.0002;
    double maxValidArea = totalScreenArea * 0.05;
    int maxValidWidth = frame0.cols / 3;
    int maxValidHeight = frame0.rows / 3;

    double maxArea = 0.0;
    cv::Rect bestInkBox;
    bool found = false;

    // Collect the valid blobs, we group them below. Averaging every blob in the
    // ROI does not work: a blob far away drags the centre off the card, so with
    // a wide ROI we only keep the blobs that sit on the same card as the biggest
    // one. For the 6 of coins these are the six discs and the centre lands in the
    // middle of the card instead of on one coin.
    struct Blob { cv::Point2d c; double area; };
    std::vector<Blob> blobs;

    // DEBUG
    // std::cout << "[briscola] findContours returned " << contours.size() << " contours" << std::endl; //debug

    for (const auto& contour : contours) {
        double area = cv::contourArea(contour);
        cv::Rect bbox = cv::boundingRect(contour);

        if (area < minValidArea || area > maxValidArea) {
            // std::cout << "  blob at " << bbox << " area=" << area
            //           << " REJECTED area (min=" << minValidArea << " max=" << maxValidArea << ")" << std::endl; //debug
            continue;
        }
        if (bbox.width > maxValidWidth || bbox.height > maxValidHeight) {
            // std::cout << "  blob at " << bbox << " REJECTED size" << std::endl; //debug
            continue;
        }

        cv::Mat rawMaskROI = rawMask(bbox);
        int rawInkPixels = cv::countNonZero(rawMaskROI);
        double fillRatio = (double)rawInkPixels / (bbox.width * bbox.height);
        if (fillRatio < 0.15) {
            // std::cout << "  blob at " << bbox << " area=" << area
            //           << " REJECTED fillRatio=" << fillRatio << std::endl; //debug
            continue;
        }

        //DEBUG
        // std::cout << "  blob at " << bbox << " area=" << area << " fillRatio=" << fillRatio << " ACCEPTED" << std::endl; //debug

        // This blob is valid: keep it, we group them after the loop.
        blobs.push_back({{bbox.x + bbox.width / 2.0, bbox.y + bbox.height / 2.0}, area});

        if (area > maxArea) {
            maxArea = area;
            bestInkBox = bbox;
            briscola.detectionScore = fillRatio;
            found = true;
        }
    }

    if (!found) return briscola;

    // Group the blobs on the same card as the biggest one and take the weighted
    // centre of only those. Anything further than about half a card is a
    // different object and is ignored.
    cv::Point2d anchor(bestInkBox.x + bestInkBox.width / 2.0,
                       bestInkBox.y + bestInkBox.height / 2.0);
    const double sameCard = 150.0;
    double sumWX = 0.0, sumWY = 0.0, sumW = 0.0;
    for (const auto& b : blobs) {
        if (cv::norm(b.c - anchor) > sameCard) continue;
        sumWX += b.c.x * b.area;
        sumWY += b.c.y * b.area;
        sumW += b.area;
    }
    if (sumW <= 0) return briscola;
    // Weighted centroid of the grouped ink blobs, in ROI-local coordinates.
    double centroidX = sumWX / sumW;
    double centroidY = sumWY / sumW;

    // Shift the ink box back to full-frame coordinates.
    bestInkBox.x += startX;
    bestInkBox.y += startY;

    // 4. Expand the ink box to the empirical visible-card
    // size (~195x210 px on a 1920x1080 frame). The ink is a symbol in the
    // middle of the card, so we grow the box outward, centered on the ink,
    // up to that target size. Axis-aligned, plain rectangle
    const int targetW = 210;
    const int targetH = 195;

    // Expansion center = area-weighted centroid of ALL ink blobs, shifted to
    // full-frame coordinates. For one-blob cards this is the same as before;
    // for multi-pip cards it sits at the card's middle, not on one pip.
    int cx = static_cast<int>(std::round(centroidX)) + startX;
    int cy = static_cast<int>(std::round(centroidY)) + startY;

    int finalW = std::max(bestInkBox.width, targetW);
    int finalH = std::max(bestInkBox.height, targetH);

    cv::Rect cardBox(cx - finalW / 2, cy - finalH / 2, finalW, finalH);
    cardBox &= cv::Rect(0, 0, frame0.cols, frame0.rows); // clamp to frame
    if (cardBox.width < 10 || cardBox.height < 10) return briscola;

    // 5. Store corners and do a plain crop (no perspective warp).
    briscola.originalCorners = {
        cv::Point2f(cardBox.x, cardBox.y),
        cv::Point2f(cardBox.x + cardBox.width, cardBox.y),
        cv::Point2f(cardBox.x + cardBox.width, cardBox.y + cardBox.height),
        cv::Point2f(cardBox.x, cardBox.y + cardBox.height)
    };

    //DEBUG
    // cv::namedWindow("[Briscola] ink box (blue) vs card box (green)", cv::WINDOW_NORMAL); //debug
    // { //debug
    //     cv::Mat dbg = frame0.clone(); //debug
    //     cv::rectangle(dbg, bestInkBox, cv::Scalar(255, 0, 0), 2); //debug
    //     cv::rectangle(dbg, cardBox, cv::Scalar(0, 255, 0), 2); //debug
    //     // cv::imshow("[Briscola] ink box (blue) vs card box (green)", dbg); //debug
    // } //debug

    // std::cout << "[briscola] ink box=" << bestInkBox << " -> card box=" << cardBox
    //           << " score(fillRatio)=" << briscola.detectionScore << std::endl; //debug

    cv::Mat rawCrop = frame0(cardBox).clone();
    float scale = 200.0f / rawCrop.cols;
    cv::resize(rawCrop, briscola.warpedImage, cv::Size(), scale, scale);

    extractFeatures(briscola.warpedImage, briscola.keypoints, briscola.descriptors);

    return briscola;
}

FrameData CardFeatureExtractor::processSingleFrame(const cv::Mat& frame, const cv::Mat& frame0, int frameNumber) {
    FrameData data;
    data.frameNumber = frameNumber;
    data.originalFrame = frame.clone(); 

    std::vector<CardRegion> regions = segmentCards(frame, frame0);

    for (const auto& region : regions) {
        cv::Rect bbox = region.boundingBox;
        
        // Final safety clamp before cropping
        bbox &= cv::Rect(0, 0, frame.cols, frame.rows);
        if (bbox.width == 0 || bbox.height == 0) continue;

        // 1. Straight crop without perspective warping
        cv::Mat rawCrop = frame(bbox).clone();
        
        // 2. Resize proportionally to a fixed width (e.g., 200px)
        // This keeps SIFT scale consistent without distorting aspect ratios
        float scale = 200.0f / rawCrop.cols;
        cv::Mat scaledCrop;
        cv::resize(rawCrop, scaledCrop, cv::Size(), scale, scale);
        
        CardFeatures features;
        features.originalCorners = region.corners; 
        features.warpedImage = scaledCrop; // Reusing the struct field for the scaled crop
        
        extractFeatures(scaledCrop, features.keypoints, features.descriptors);

        // 3. Strict memory safety check before pushing
        if (features.keypoints.size() > 15 && !features.descriptors.empty()) {
            data.detectedCards.push_back(features);
        }
    }
    return data;
}

std::vector<CardRegion> CardFeatureExtractor::segmentCards(const cv::Mat& currentFrame, const cv::Mat& blurredFrame0) {
    std::vector<CardRegion> foundCards;

    cv::Mat blurredCurrent;
    cv::GaussianBlur(currentFrame, blurredCurrent, cv::Size(5, 5), 0);

    // Convert both to Lab. Euclidean distance in Lab tracks perceptual
    // color difference better than a BGR absdiff->gray collapse
    cv::Mat labCurrent, labBackground;
    cv::cvtColor(blurredCurrent, labCurrent, cv::COLOR_BGR2Lab);
    cv::cvtColor(blurredFrame0, labBackground, cv::COLOR_BGR2Lab);

    cv::Mat labCurrentF, labBackgroundF;
    labCurrent.convertTo(labCurrentF, CV_32FC3);
    labBackground.convertTo(labBackgroundF, CV_32FC3);

    cv::Mat diffF;
    cv::subtract(labCurrentF, labBackgroundF, diffF);

    std::vector<cv::Mat> ch(3);
    cv::split(diffF, ch); // ch[0]=L diff, ch[1]=a diff, ch[2]=b diff

    // Weight chroma (a,b) higher than lightness (L)
    const float wL = 0.6f, wA = 1.3f, wB = 1.3f;

    cv::Mat distSq =
        wL * wL * ch[0].mul(ch[0]) +
        wA * wA * ch[1].mul(ch[1]) +
        wB * wB * ch[2].mul(ch[2]);

    cv::Mat dist;
    cv::sqrt(distSq, dist);

    cv::Mat dist8u;
    dist.convertTo(dist8u, CV_8U); // clips >255

    cv::Mat mask;

    int labDiffThresholdValue = 22;
    cv::threshold(dist8u, mask, labDiffThresholdValue, 255, cv::THRESH_BINARY);

    // refining mask through morphological operations
    cv::Mat kernelOpen = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9));
    cv::Mat kernelClose = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(11, 11));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernelOpen);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernelClose);


    // cv::namedWindow("[SegmentCards] current frame", cv::WINDOW_NORMAL); cv::imshow("[SegmentCards] current frame", currentFrame); //debug
    // cv::namedWindow("[SegmentCards] lab diff", cv::WINDOW_NORMAL); cv::imshow("[SegmentCards] lab diff", diffF); //debug
    // cv::namedWindow("[SegmentCards] mask", cv::WINDOW_NORMAL); cv::imshow("[SegmentCards] mask", mask); //debug

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);


    int minAcceptableArea = 4000;
    int maxAcceptableArea = 200000;
    float minAspectRatio = 0.5;
    float maxAspectRatio = 5.0;
    float minFillRatio = 0.35;

    float minOverlapsAspectRatio = 1.2;
    float maxOverlapsAspectRatio = 3.0;
    float maxOverlapsFillRatio = 0.65;
    int minOverlapsArea = 100000;
    for (const auto& contour : contours) {
        double area = cv::contourArea(contour);
        if (area < minAcceptableArea || area > maxAcceptableArea) continue;

        cv::RotatedRect rect = cv::minAreaRect(contour);
        
        float minDim = std::min(rect.size.width, rect.size.height);
        float maxDim = std::max(rect.size.width, rect.size.height);
        if (minDim == 0) continue;
        
        // Inside the segmentCards contour loop:
        float aspectRatio = maxDim / minDim;
        double rectArea = rect.size.width * rect.size.height;
        double fillRatio = area / rectArea;

        // ... standard card processing proceeds below if it passed the checks
        if (aspectRatio < minAspectRatio || aspectRatio > maxAspectRatio) continue;
        if (fillRatio < minFillRatio) continue;

        // 2. THE CLEAVER: Split weird blobs across their longest axis
        if (aspectRatio < minOverlapsAspectRatio || aspectRatio > maxOverlapsAspectRatio || fillRatio < maxOverlapsFillRatio || rectArea > minOverlapsArea) {
            cv::Point2f pts[4];
            rect.points(pts);

            // Calculate edge lengths to find the longest axis
            float dist01 = cv::norm(pts[0] - pts[1]);
            float dist12 = cv::norm(pts[1] - pts[2]);

            CardRegion half1, half2;

            if (dist01 > dist12) {
                // The 0-1 and 2-3 edges are the longest. Slice through them.
                cv::Point2f mid01 = (pts[0] + pts[1]) * 0.5f;
                cv::Point2f mid23 = (pts[2] + pts[3]) * 0.5f;
                
                half1.corners = {pts[0], mid01, mid23, pts[3]};
                half2.corners = {mid01, pts[1], pts[2], mid23};
            } else {
                // The 1-2 and 3-0 edges are the longest. Slice through them.
                cv::Point2f mid12 = (pts[1] + pts[2]) * 0.5f;
                cv::Point2f mid30 = (pts[3] + pts[0]) * 0.5f;

                half1.corners = {pts[0], pts[1], mid12, mid30};
                half2.corners = {mid30, mid12, pts[2], pts[3]};
            }

            // Clamp half1 to screen bounds and push
            half1.boundingBox = cv::boundingRect(half1.corners) & cv::Rect(0, 0, currentFrame.cols, currentFrame.rows);
            if (half1.boundingBox.width > 0 && half1.boundingBox.height > 0) {
                foundCards.push_back(half1);
            }

            // Clamp half2 to screen bounds and push
            half2.boundingBox = cv::boundingRect(half2.corners) & cv::Rect(0, 0, currentFrame.cols, currentFrame.rows);
            if (half2.boundingBox.width > 0 && half2.boundingBox.height > 0) {
                foundCards.push_back(half2);
            }

            continue; // Move to the next contour, we are done with this blob
        }

        cv::Point2f rectCorners[4];
        rect.points(rectCorners);

        CardRegion region;
        for(int i = 0; i < 4; ++i) {
            region.corners.push_back(rectCorners[i]);
        }
        region.boundingBox = rect.boundingRect();
        foundCards.push_back(region);
    }
    return foundCards;
}

void CardFeatureExtractor::extractFeatures(const cv::Mat& image, std::vector<cv::KeyPoint>& keypoints, cv::Mat& descriptors) {
    cv::Mat gray;
    if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = image;
    }
    siftDetector->detectAndCompute(gray, cv::noArray(), keypoints, descriptors);
}