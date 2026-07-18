//
//  Author: Mahdi Gheysari
//

#include "RoundAnalyzer.hpp"
#include <algorithm>
#include <cctype>
#include <climits>
#include <filesystem>
#include <map>
#include <stdexcept>
namespace fs = std::filesystem;

static bool parseReferenceName(const std::string& file, Card& out) {
    std::string stem = fs::path(file).stem().string();
    auto dash = stem.find('-');
    if (dash == std::string::npos) return false;
    try { out.rank = std::stoi(stem.substr(0, dash)); } catch (...) { return false; }
    out.suit = stem.substr(dash + 1);
    for (auto& c : out.suit) c = (char)std::tolower((unsigned char)c);
    return out.rank >= 1 && out.rank <= 10;
}

// RootSIFT. Normalize with L1 and take the square root, then the normal L2
// matcher behaves like the Hellinger distance. It is basically free accuracy.
static void rootSift(cv::Mat& descriptors) {
    for (int i = 0; i < descriptors.rows; ++i) {
        cv::Mat row = descriptors.row(i);
        double n = cv::norm(row, cv::NORM_L1) + 1e-7;
        row /= n;
        cv::sqrt(row, row);
    }
}

static cv::Mat hueHistogram(const cv::Mat& bgr) {
    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> channels;
    cv::split(hsv, channels);
    cv::Mat mask = (channels[1] > 50) & (channels[2] > 40);
    int bins = 24;
    float range[] = {0, 180};
    const float* ranges = range;
    int channel[] = {0};
    cv::Mat hist;
    cv::calcHist(&hsv, 1, channel, mask, hist, 1, &bins, &ranges);
    cv::normalize(hist, hist, 1, 0, cv::NORM_L1);
    return hist;
}

RoundAnalyzer::RoundAnalyzer(const std::string& referenceDir) {
    siftDetector = cv::SIFT::create(0, 3, 0.04, 10);
    matcher = cv::makePtr<cv::BFMatcher>(cv::NORM_L2);
    clahe = cv::createCLAHE(2.0, cv::Size(8, 8));

    for (const auto& entry : fs::directory_iterator(referenceDir)) {
        Card id;
        if (!parseReferenceName(entry.path().filename().string(), id)) continue;
        cv::Mat color = cv::imread(entry.path().string(), cv::IMREAD_COLOR);
        if (color.empty()) continue;
        cv::resize(color, color, cv::Size(), 0.5, 0.5);

        cv::Mat gray;
        cv::cvtColor(color, gray, cv::COLOR_BGR2GRAY);
        clahe->apply(gray, gray);

        ReferenceCard ref;
        ref.id = id;
        ref.size = gray.size();
        siftDetector->detectAndCompute(gray, cv::noArray(), ref.keypoints, ref.descriptors);
        rootSift(ref.descriptors);
        ref.colorHist = hueHistogram(color);
        references.push_back(ref);
    }
    if (references.size() != 40)
        throw std::runtime_error("expected 40 reference cards, found " +
                                 std::to_string(references.size()));
}

// A wrong card can still get some matches by luck, so we map the 4 corners of
// the reference with the homography and we keep it only if it looks like a real
// card: convex, sensible area and around 2:3 sides.
bool RoundAnalyzer::isCardShaped(const cv::Mat& H, cv::Size refSize, double frameArea,
                                 cv::Point2f& centerOut, std::vector<cv::Point2f>* quadOut) {
    std::vector<cv::Point2f> corners = {
        {0, 0}, {(float)refSize.width, 0},
        {(float)refSize.width, (float)refSize.height}, {0, (float)refSize.height}};
    std::vector<cv::Point2f> projected;
    cv::perspectiveTransform(corners, projected, H);

    double area = std::abs(cv::contourArea(projected));
    if (area < 0.008 * frameArea || area > 0.18 * frameArea) return false;
    if (!cv::isContourConvex(projected)) return false;

    cv::RotatedRect rect = cv::minAreaRect(projected);
    float w = rect.size.width, h = rect.size.height;
    if (w <= 0 || h <= 0) return false;
    if (w > h) std::swap(w, h);
    double aspect = w / h;
    if (aspect < 0.45 || aspect > 0.88) return false;
    if (area / (double)rect.size.area() < 0.75) return false;

    centerOut = rect.center;
    if (quadOut) *quadOut = projected;
    return true;
}

std::vector<RoundAnalyzer::CardMatch> RoundAnalyzer::matchFrame(const cv::Mat& frameBgr) {
    std::vector<CardMatch> found;
    if (frameBgr.empty()) return found;

    cv::Mat colorSmall = frameBgr;
    if (frameScale != 1.0)
        cv::resize(frameBgr, colorSmall, cv::Size(), frameScale, frameScale);
    cv::Mat gray;
    cv::cvtColor(colorSmall, gray, cv::COLOR_BGR2GRAY);
    clahe->apply(gray, gray);

    std::vector<cv::KeyPoint> frameKp;
    cv::Mat frameDesc;
    siftDetector->detectAndCompute(gray, cv::noArray(), frameKp, frameDesc);
    if (frameDesc.empty()) return found;
    rootSift(frameDesc);
    double frameArea = (double)gray.rows * gray.cols;

    for (const auto& ref : references) {
        if (ref.descriptors.rows < 2) continue;
        std::vector<std::vector<cv::DMatch>> knn;
        matcher->knnMatch(ref.descriptors, frameDesc, knn, 2);

        std::vector<cv::Point2f> src, dst;
        for (const auto& m : knn)
            if (m.size() == 2 && m[0].distance < loweRatio * m[1].distance) {
                src.push_back(ref.keypoints[m[0].queryIdx].pt);
                dst.push_back(frameKp[m[0].trainIdx].pt);
            }
        if ((int)src.size() < minGoodMatches) continue;

        cv::Mat inlierMask;
        cv::Mat H = cv::findHomography(src, dst, cv::RANSAC, 4.0, inlierMask);
        if (H.empty()) continue;

        cv::Point2f center;
        std::vector<cv::Point2f> quad;
        if (!isCardShaped(H, ref.size, frameArea, center, &quad)) continue;
        int inliers = cv::countNonZero(inlierMask);
        if (inliers < minInliers) continue;

        double colorSim = 1.0;
        if (std::abs(cv::determinant(H)) > 1e-8) {
            try {
                cv::Mat cardColor;
                cv::warpPerspective(colorSmall, cardColor, H, ref.size, cv::WARP_INVERSE_MAP);
                colorSim = cv::compareHist(hueHistogram(cardColor), ref.colorHist,
                                           cv::HISTCMP_INTERSECT);
            } catch (const cv::Exception&) { colorSim = 1.0; }
        }
        double score = inliers * (0.4 + 0.6 * colorSim);
        found.push_back({ref.id, score, center, quad});
    }
    return found;
}

RoundResult RoundAnalyzer::analyze(const std::vector<FrameData>& frames, int roundNumber) {
    RoundResult result;
    result.round = roundNumber;

    struct Track { double score = 0; int hits = 0, first = INT_MAX; float cy = 0; };
    std::map<std::pair<int, std::string>, Track> tracks;
    for (const auto& frame : frames) {
        for (const auto& m : matchFrame(frame.originalFrame)) {
            auto& t = tracks[{m.card.rank, m.card.suit}];
            t.hits++;
            t.first = std::min(t.first, frame.frameNumber);
            if (m.score > t.score) { t.score = m.score; t.cy = m.center.y; }
        }
    }

    std::pair<int, std::string> brisKey{0, ""};
    int brisHits = -1, brisFirst = INT_MAX;
    for (const auto& [key, t] : tracks)
        if (t.hits > brisHits || (t.hits == brisHits && t.first < brisFirst)) {
            brisHits = t.hits; brisFirst = t.first; brisKey = key;
        }
    if (brisKey.first != 0) result.briscola = {brisKey.first, brisKey.second};

    auto byScore = [](const auto& a, const auto& b) { return a.second.score > b.second.score; };
    std::vector<std::pair<std::pair<int, std::string>, Track>> played, all;
    for (const auto& [key, t] : tracks) {
        all.push_back({key, t});
        if (key != brisKey) played.push_back({key, t});
    }
    std::sort(played.begin(), played.end(), byScore);
    std::sort(all.begin(), all.end(), byScore);
    auto& pool = (played.size() >= 2) ? played : all;
    if (pool.size() < 2) return result;

    const auto& first  = pool[0];
    const auto& second = pool[1];
    const auto& north = (first.second.cy <= second.second.cy) ? first : second;
    const auto& south = (first.second.cy <= second.second.cy) ? second : first;
    result.north = {north.first.first, north.first.second};
    result.south = {south.first.first, south.first.second};
    result.leader = (north.second.first <= south.second.first) ? "North" : "South";
    return result;
}
