//
//  Author: Mahdi Gheysari
//

#include "TemplateAnalyzer.hpp"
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

TemplateAnalyzer::TemplateAnalyzer(const std::string& referenceDir) {
    for (const auto& entry : fs::directory_iterator(referenceDir)) {
        Card id;
        if (!parseReferenceName(entry.path().filename().string(), id)) continue;
        cv::Mat color = cv::imread(entry.path().string(), cv::IMREAD_COLOR);
        if (color.empty()) continue;

        if (color.cols > color.rows) cv::rotate(color, color, cv::ROTATE_90_CLOCKWISE);
        int h = color.rows * REF_WIDTH / color.cols;
        cv::resize(color, color, cv::Size(REF_WIDTH, h));

        ReferenceCard ref;
        ref.id = id;
        cv::cvtColor(color, ref.gray, cv::COLOR_BGR2GRAY);
        ref.colorHist = hueHistogram(color);
        references.push_back(ref);
    }
    if (references.size() != 40)
        throw std::runtime_error("expected 40 reference cards, found " +
                                 std::to_string(references.size()));
}

// Cards are the brightest thing on the table. Otsu on the L channel finds the
// cut by itself, this matters because the last rounds of game4 are darker.
cv::Mat TemplateAnalyzer::buildMask(const cv::Mat& frameBgr) {
    cv::Mat lab, L, mask;
    cv::cvtColor(frameBgr, lab, cv::COLOR_BGR2Lab);
    cv::extractChannel(lab, L, 0);
    double otsu = cv::threshold(L, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    if (otsu < 140) cv::threshold(L, mask, 140, 255, cv::THRESH_BINARY);

    cv::morphologyEx(mask, mask, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7)));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(11, 11)));
    return mask;
}

cv::Mat TemplateAnalyzer::rectify(const cv::Mat& frameBgr, const cv::RotatedRect& rect) {
    cv::Point2f corners[4];
    rect.points(corners);
    int w = (int)rect.size.width, h = (int)rect.size.height;
    if (w < 10 || h < 10) return cv::Mat();
    std::vector<cv::Point2f> src(corners, corners + 4);
    std::vector<cv::Point2f> dst = {
        {0, (float)h - 1}, {0, 0}, {(float)w - 1, 0}, {(float)w - 1, (float)h - 1}};
    cv::Mat M = cv::getPerspectiveTransform(src, dst);
    cv::Mat crop;
    cv::warpPerspective(frameBgr, crop, M, cv::Size(w, h));
    return crop;
}

const cv::Mat& TemplateAnalyzer::referenceImage(const Card& card) const {
    static cv::Mat empty;
    for (const auto& r : references)
        if (r.id.rank == card.rank && r.id.suit == card.suit) return r.gray;
    return empty;
}

std::vector<cv::RotatedRect> TemplateAnalyzer::segmentCards(const cv::Mat& frameBgr) {
    cv::Mat mask = buildMask(frameBgr);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    double frameArea = (double)frameBgr.rows * frameBgr.cols;
    std::vector<cv::RotatedRect> found;
    for (const auto& contour : contours) {
        double area = cv::contourArea(contour);
        if (area < 0.006 * frameArea || area > 0.12 * frameArea) continue;
        cv::RotatedRect rect = cv::minAreaRect(contour);
        float w = rect.size.width, h = rect.size.height;
        float shortSide = std::min(w, h), longSide = std::max(w, h);
        if (shortSide < 100) continue;
        double solidity = area / (double)(w * h);

        if (solidity >= 0.75 && longSide < 520 && shortSide < 300) {
            found.push_back(rect);
        } else if (solidity >= 0.6 && longSide >= 560 && longSide <= 800 &&
                   shortSide >= 150 && shortSide <= 260) {
            cv::Point2f center = rect.center;
            double rad = rect.angle * CV_PI / 180.0;
            if (h > w) {
                cv::Point2f off(-(float)std::sin(rad) * h / 4, (float)std::cos(rad) * h / 4);
                found.push_back({center - off, {w, h / 2}, rect.angle});
                found.push_back({center + off, {w, h / 2}, rect.angle});
            } else {
                cv::Point2f off((float)std::cos(rad) * w / 4, (float)std::sin(rad) * w / 4);
                found.push_back({center - off, {w / 2, h}, rect.angle});
                found.push_back({center + off, {w / 2, h}, rect.angle});
            }
        }
    }
    return found;
}

// Template matching instead of sift. The coins cards have the same pip repeated
// many times and the sift ratio test throws all of them away (every pip matches
// every other pip), but NCC compares the whole card so it doesn't care.
// Also a half covered card just slides inside the reference and still matches.
std::pair<Card, double> TemplateAnalyzer::identifyCard(const cv::Mat& cropBgr) {
    Card best;
    double bestScore = -1;
    cv::Mat cropHist = hueHistogram(cropBgr);
    cv::Mat gray;
    cv::cvtColor(cropBgr, gray, cv::COLOR_BGR2GRAY);

    for (int rot = 0; rot < 4; ++rot) {
        cv::Mat t = gray.clone();
        if (rot == 1) cv::rotate(gray, t, cv::ROTATE_90_CLOCKWISE);
        if (rot == 2) cv::rotate(gray, t, cv::ROTATE_180);
        if (rot == 3) cv::rotate(gray, t, cv::ROTATE_90_COUNTERCLOCKWISE);
        int h = t.rows * REF_WIDTH / std::max(t.cols, 1);
        if (h < 60) continue;
        cv::resize(t, t, cv::Size(REF_WIDTH, h));

        for (const auto& ref : references) {
            cv::Mat tpl = t;
            if (tpl.rows > ref.gray.rows)
                tpl = t(cv::Rect(0, 0, REF_WIDTH, ref.gray.rows)).clone();

            cv::Mat response;
            cv::matchTemplate(ref.gray, tpl, response, cv::TM_CCOEFF_NORMED);
            double ncc;
            cv::minMaxLoc(response, nullptr, &ncc);
            double color = cv::compareHist(cropHist, ref.colorHist, cv::HISTCMP_INTERSECT);
            double score = ncc * (0.4 + 0.6 * color);
            if (score > bestScore) { bestScore = score; best = ref.id; }
        }
    }
    return {best, bestScore};
}

RoundResult TemplateAnalyzer::analyze(const std::vector<FrameData>& frames, int roundNumber) {
    RoundResult result;
    result.round = roundNumber;

    struct Track { double score = 0; int hits = 0, first = INT_MAX; float cy = 0; };
    std::map<std::pair<int, std::string>, Track> tracks;
    for (const auto& frame : frames) {
        for (const auto& rect : segmentCards(frame.originalFrame)) {
            cv::Mat crop = rectify(frame.originalFrame, rect);
            if (crop.empty()) continue;
            auto [card, score] = identifyCard(crop);
            if (score < minScore) continue;
            auto& t = tracks[{card.rank, card.suit}];
            t.hits++;
            t.first = std::min(t.first, frame.frameNumber);
            t.cy = rect.center.y;
            t.score = std::max(t.score, score);
        }
    }

    int samples = (int)frames.size();
    std::pair<int, std::string> brisKey{0, ""};
    for (const auto& [key, t] : tracks)
        if (t.hits >= (int)(0.7 * samples) && t.first <= 25)
            if (brisKey.first == 0 || t.hits > tracks[brisKey].hits) brisKey = key;
    if (brisKey.first != 0) result.briscola = {brisKey.first, brisKey.second};

    std::vector<std::pair<std::pair<int, std::string>, Track>> played;
    for (const auto& [key, t] : tracks)
        if (key != brisKey) played.push_back({key, t});
    std::sort(played.begin(), played.end(),
              [](const auto& a, const auto& b) { return a.second.score > b.second.score; });
    if (played.size() < 2) return result;

    const auto& first  = played[0];
    const auto& second = played[1];
    const auto& north = (first.second.cy <= second.second.cy) ? first : second;
    const auto& south = (first.second.cy <= second.second.cy) ? second : first;
    result.north = {north.first.first, north.first.second};
    result.south = {south.first.first, south.first.second};
    result.leader = (north.second.first <= south.second.first) ? "North" : "South";
    return result;
}
