//
//  Author: Mahdi Gheysari
//

// Makes the pictures we put in the report. Everything here calls the same
// classes that the real pipeline uses, so what you see is what the system sees.

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#include "RoundAnalyzer.hpp"
#include "TemplateAnalyzer.hpp"
namespace fs = std::filesystem;

namespace {

std::string DATA, OUT;

cv::Mat frameAt(const std::string& video, double frac) {
    cv::VideoCapture cap(video);
    int n = (int)cap.get(cv::CAP_PROP_FRAME_COUNT);
    cap.set(cv::CAP_PROP_POS_FRAMES, std::max(0, std::min(n - 1, (int)(n * frac))));
    cv::Mat f;
    cap.read(f);
    return f;
}

// the banner has to fit the panel, on the narrow ones a fixed size gets cut
cv::Mat labelled(const cv::Mat& img, const std::string& text, int height = 44) {
    cv::Mat out;
    cv::copyMakeBorder(img, out, height, 0, 0, 0, cv::BORDER_CONSTANT, {0, 0, 0});

    double scale = 0.95;
    int thick = 2;
    for (; scale > 0.3; scale -= 0.05) {
        int base = 0;
        cv::Size s = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, thick, &base);
        if (s.width <= out.cols - 20) break;
    }
    cv::putText(out, text, {10, height - 12}, cv::FONT_HERSHEY_SIMPLEX, scale,
                {255, 255, 255}, thick);
    return out;
}

cv::Mat fitWidth(const cv::Mat& img, int w) {
    cv::Mat o;
    cv::resize(img, o, cv::Size(w, img.rows * w / std::max(img.cols, 1)));
    return o;
}

// puts images next to each other, they can have different heights
cv::Mat sideBySide(std::vector<cv::Mat> imgs, int gap = 12) {
    int h = 0, w = 0;
    for (auto& i : imgs) { h = std::max(h, i.rows); w += i.cols + gap; }
    cv::Mat out(h, w - gap, CV_8UC3, cv::Scalar(255, 255, 255));
    int x = 0;
    for (auto& i : imgs) {
        cv::Mat c = i;
        if (c.channels() == 1) cv::cvtColor(c, c, cv::COLOR_GRAY2BGR);
        c.copyTo(out(cv::Rect(x, 0, c.cols, c.rows)));
        x += c.cols + gap;
    }
    return out;
}

std::string refPath(const std::string& name) { return DATA + "/Briscola_Trentine/" + name + ".JPG"; }

// ---- 1. some of the 40 reference cards -------------------------------------
void figReferences() {
    std::vector<std::string> names = {"1-clubs", "3-cups", "10-spades", "8-clubs", "6-coins",
                                      "9-cups", "2-coins", "1-coins", "4-spades", "7-cups"};
    std::vector<cv::Mat> row1, row2;
    for (size_t i = 0; i < names.size(); ++i) {
        cv::Mat c = cv::imread(refPath(names[i]));
        if (c.empty()) continue;
        if (c.cols > c.rows) cv::rotate(c, c, cv::ROTATE_90_CLOCKWISE);
        c = fitWidth(c, 150);
        c = labelled(c, names[i], 34);
        (i < 5 ? row1 : row2).push_back(c);
    }
    cv::Mat a = sideBySide(row1), b = sideBySide(row2);
    int w = std::max(a.cols, b.cols);
    cv::Mat out(a.rows + b.rows + 10, w, CV_8UC3, cv::Scalar(255, 255, 255));
    a.copyTo(out(cv::Rect(0, 0, a.cols, a.rows)));
    b.copyTo(out(cv::Rect(0, a.rows + 10, b.cols, b.rows)));
    cv::imwrite(OUT + "/fig_references.png", out);
    std::cout << "fig_references.png\n";
}

// ---- 2. keypoints: the rich card against the poor one ----------------------
void figKeypoints() {
    // exactly what RoundAnalyzer does to the references: half size, then CLAHE,
    // then SIFT. So the numbers here are the ones the pipeline really works with.
    auto sift = cv::SIFT::create(0, 3, 0.04, 10);
    auto clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
    std::vector<cv::Mat> panels;
    for (const std::string& n : {"1-clubs", "4-spades", "3-cups", "6-coins"}) {
        cv::Mat c = cv::imread(refPath(n));
        if (c.empty()) continue;
        if (c.cols > c.rows) cv::rotate(c, c, cv::ROTATE_90_CLOCKWISE);
        cv::resize(c, c, cv::Size(), 0.5, 0.5);
        cv::Mat g;
        cv::cvtColor(c, g, cv::COLOR_BGR2GRAY);
        clahe->apply(g, g);
        std::vector<cv::KeyPoint> kp;
        sift->detect(g, kp);
        cv::Mat drawn;
        cv::drawKeypoints(c, kp, drawn, {0, 255, 0},
                          cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        drawn = fitWidth(drawn, 250);
        panels.push_back(labelled(drawn, n + ": " + std::to_string(kp.size()) + " kp"));
        std::cout << "   keypoints " << n << " = " << kp.size() << "\n";
    }
    cv::imwrite(OUT + "/fig_keypoints.png", sideBySide(panels));
    std::cout << "fig_keypoints.png\n";
}

// ---- 3. sift matching a reference into a frame -----------------------------
void figMatches() {
    auto sift = cv::SIFT::create(0, 3, 0.04, 10);
    cv::BFMatcher bf(cv::NORM_L2);
    cv::Mat refc = cv::imread(refPath("1-clubs"));
    if (refc.cols > refc.rows) cv::rotate(refc, refc, cv::ROTATE_90_CLOCKWISE);
    cv::resize(refc, refc, cv::Size(), 0.5, 0.5);
    cv::Mat refg;
    cv::cvtColor(refc, refg, cv::COLOR_BGR2GRAY);
    std::vector<cv::KeyPoint> rkp;
    cv::Mat rd;
    sift->detectAndCompute(refg, cv::noArray(), rkp, rd);

    cv::Mat frame = frameAt(DATA + "/game1/game1round5.mp4", 0.85);
    cv::Mat small;
    cv::resize(frame, small, cv::Size(), 0.6, 0.6);
    cv::Mat fg;
    cv::cvtColor(small, fg, cv::COLOR_BGR2GRAY);
    std::vector<cv::KeyPoint> fkp;
    cv::Mat fd;
    sift->detectAndCompute(fg, cv::noArray(), fkp, fd);

    std::vector<std::vector<cv::DMatch>> knn;
    bf.knnMatch(rd, fd, knn, 2);
    std::vector<cv::DMatch> good;
    std::vector<cv::Point2f> src, dst;
    for (auto& m : knn)
        if (m.size() == 2 && m[0].distance < 0.75f * m[1].distance) {
            good.push_back(m[0]);
            src.push_back(rkp[m[0].queryIdx].pt);
            dst.push_back(fkp[m[0].trainIdx].pt);
        }
    cv::Mat inlierMask, H;
    if (src.size() >= 4) H = cv::findHomography(src, dst, cv::RANSAC, 4.0, inlierMask);
    std::vector<cv::DMatch> inliers;
    for (size_t i = 0; i < good.size(); ++i)
        if (!inlierMask.empty() && inlierMask.at<uchar>((int)i)) inliers.push_back(good[i]);

    if (!H.empty()) {
        std::vector<cv::Point2f> corners = {{0, 0}, {(float)refg.cols, 0},
                                            {(float)refg.cols, (float)refg.rows}, {0, (float)refg.rows}};
        std::vector<cv::Point2f> proj;
        cv::perspectiveTransform(corners, proj, H);
        std::vector<cv::Point> poly;
        for (auto& p : proj) poly.push_back({(int)p.x, (int)p.y});
        cv::polylines(small, poly, true, {0, 255, 0}, 3);
    }
    // drawMatches pads the shorter image with black, and the reference is much
    // shorter than the frame, so we were getting a big black band. we blow the
    // reference up to the frame height and we move the points with it.
    double up = (double)small.rows / refc.rows;
    cv::Mat refBig;
    cv::resize(refc, refBig, cv::Size(), up, up);
    std::vector<cv::KeyPoint> rkpBig = rkp;
    for (auto& k : rkpBig) {
        k.pt *= (float)up;
        k.size *= (float)up;
    }

    cv::Mat vis;
    cv::drawMatches(refBig, rkpBig, small, fkp, inliers, vis, {0, 255, 0}, cv::Scalar::all(-1),
                    std::vector<char>(), cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
    cv::imwrite(OUT + "/fig_matches.png",
                labelled(vis, "1-clubs found in game1 round5: " + std::to_string(inliers.size()) +
                              " inliers after RANSAC"));
    std::cout << "fig_matches.png\n";
}

// ---- 4. why the bright mask works on wood but not on the cloth -------------
void figMasks(TemplateAnalyzer& templ) {
    std::vector<cv::Mat> panels;
    struct S { std::string video; double frac; std::string name; };
    for (const S& s : {S{DATA + "/game1/game1round5.mp4", 0.85, "game1 (cloth)"},
                       S{DATA + "/game4/game4round5.mp4", 0.70, "game4 (wood)"}}) {
        cv::Mat f = frameAt(s.video, s.frac);
        if (f.empty()) continue;
        cv::Mat mask = templ.buildMask(f);
        double cover = 100.0 * cv::countNonZero(mask) / (double)(mask.rows * mask.cols);
        cv::Mat m3;
        cv::cvtColor(mask, m3, cv::COLOR_GRAY2BGR);
        char buf[80];
        snprintf(buf, sizeof(buf), "%s  mask = %.1f%%", s.name.c_str(), cover);
        panels.push_back(labelled(fitWidth(f, 280), s.name));
        panels.push_back(labelled(fitWidth(m3, 280), buf));
    }
    cv::imwrite(OUT + "/fig_masks.png", sideBySide(panels));
    std::cout << "fig_masks.png\n";
}

// ---- 5. the steps of the template strategy --------------------------------
void figTemplateSteps(TemplateAnalyzer& templ) {
    cv::Mat f = frameAt(DATA + "/game4/game4round5.mp4", 0.70);
    if (f.empty()) return;
    cv::Mat mask = templ.buildMask(f);
    auto rects = templ.segmentCards(f);

    cv::Mat boxes = f.clone();
    for (auto& r : rects) {
        cv::Point2f p[4];
        r.points(p);
        for (int i = 0; i < 4; ++i) cv::line(boxes, p[i], p[(i + 1) % 4], {0, 255, 0}, 4);
    }
    std::vector<cv::Mat> panels;
    cv::Mat m3;
    cv::cvtColor(mask, m3, cv::COLOR_GRAY2BGR);
    panels.push_back(labelled(fitWidth(f, 250), "1. frame"));
    panels.push_back(labelled(fitWidth(m3, 250), "2. otsu on L"));
    panels.push_back(labelled(fitWidth(boxes, 250), "3. card blobs"));

    // the crop we cut, and next to it the reference that wins the NCC
    if (!rects.empty()) {
        cv::Mat crop = templ.rectify(f, rects[0]);
        if (!crop.empty()) {
            auto [card, score] = templ.identifyCard(crop);
            cv::Mat ref = templ.referenceImage(card);
            char buf[64];
            snprintf(buf, sizeof(buf), "5. best match %d %s", card.rank, card.suit.c_str());
            panels.push_back(labelled(fitWidth(crop, 150), "4. rectified"));
            if (!ref.empty()) {
                cv::Mat r3;
                cv::cvtColor(ref, r3, cv::COLOR_GRAY2BGR);
                panels.push_back(labelled(fitWidth(r3, 150), buf));
            }
        }
    }
    cv::imwrite(OUT + "/fig_template_steps.png", sideBySide(panels));
    std::cout << "fig_template_steps.png\n";
}

// ---- 6. the two strategies on the same game4 frame -------------------------
void figSiftVsTemplate(RoundAnalyzer& sift, TemplateAnalyzer& templ) {
    // take the frame of the round where the template finds the most cards, so we
    // compare the two strategies on a moment where the cards are really there
    cv::Mat f;
    std::vector<cv::RotatedRect> rects;
    for (double frac : {0.50, 0.65, 0.80, 0.92}) {
        cv::Mat cand = frameAt(DATA + "/game4/game4round5.mp4", frac);
        if (cand.empty()) continue;
        auto r = templ.segmentCards(cand);
        if (f.empty() || r.size() > rects.size()) { f = cand.clone(); rects = r; }
    }
    if (f.empty()) return;

    // both panels are drawn on the full size frame so the boxes and the text
    // have the same size on the two sides. The sift quads come from the small
    // frame so we scale them back up.
    cv::Mat left = f.clone(), right = f.clone();
    auto sm = sift.matchFrame(f);
    double up = 1.0 / sift.frameScale;
    for (auto& m : sm) {
        std::vector<cv::Point> poly;
        for (auto& p : m.quad) poly.push_back({(int)(p.x * up), (int)(p.y * up)});
        cv::polylines(left, poly, true, {0, 255, 0}, 4);
        cv::putText(left, std::to_string(m.card.rank) + " " + m.card.suit,
                    cv::Point2f(m.center.x * up - 70, m.center.y * up),
                    cv::FONT_HERSHEY_SIMPLEX, 1.1, {0, 255, 255}, 3);
    }

    int nT = 0;
    for (auto& r : rects) {
        cv::Mat crop = templ.rectify(f, r);
        if (crop.empty()) continue;
        auto [card, score] = templ.identifyCard(crop);
        if (score < templ.minScore) continue;
        ++nT;
        cv::Point2f p[4];
        r.points(p);
        for (int i = 0; i < 4; ++i) cv::line(right, p[i], p[(i + 1) % 4], {0, 255, 0}, 4);
        cv::putText(right, std::to_string(card.rank) + " " + card.suit,
                    r.center + cv::Point2f(-70, 0), cv::FONT_HERSHEY_SIMPLEX, 1.1,
                    {0, 255, 255}, 3);
    }

    cv::Mat a = labelled(fitWidth(left, 400), "SIFT: " + std::to_string(sm.size()) + " cards found");
    cv::Mat b = labelled(fitWidth(right, 400),
                         "template: " + std::to_string(nT) + " cards found");
    cv::imwrite(OUT + "/fig_sift_vs_template.png", sideBySide({a, b}));
    std::cout << "fig_sift_vs_template.png (sift " << sm.size() << ", templ " << nT << ")\n";
}

// ---- 7. one good round from every game ------------------------------------
void figPerGame(RoundAnalyzer& sift, TemplateAnalyzer& templ) {
    struct S { int game; int round; double frac; bool useTemplate; };
    std::vector<S> picks = {{1, 5, 0.85, false}, {2, 3, 0.80, false},
                            {3, 8, 0.75, false}, {4, 5, 0.70, true}};
    std::vector<cv::Mat> panels;
    for (auto& s : picks) {
        std::string v = DATA + "/game" + std::to_string(s.game) + "/game" +
                        std::to_string(s.game) + "round" + std::to_string(s.round) + ".mp4";
        cv::Mat f = frameAt(v, s.frac);
        if (f.empty()) continue;
        cv::Mat canvas = f.clone();
        if (s.useTemplate) {
            for (auto& r : templ.segmentCards(f)) {
                cv::Mat crop = templ.rectify(f, r);
                if (crop.empty()) continue;
                auto [card, score] = templ.identifyCard(crop);
                if (score < templ.minScore) continue;
                cv::Point2f p[4];
                r.points(p);
                for (int i = 0; i < 4; ++i) cv::line(canvas, p[i], p[(i + 1) % 4], {0, 255, 0}, 4);
                cv::putText(canvas, std::to_string(card.rank) + " " + card.suit,
                            r.center + cv::Point2f(-60, 0), cv::FONT_HERSHEY_SIMPLEX, 1.0,
                            {0, 255, 255}, 3);
            }
        } else {
            cv::resize(f, canvas, cv::Size(), sift.frameScale, sift.frameScale);
            for (auto& m : sift.matchFrame(f)) {
                std::vector<cv::Point> poly;
                for (auto& p : m.quad) poly.push_back({(int)p.x, (int)p.y});
                cv::polylines(canvas, poly, true, {0, 255, 0}, 3);
                cv::putText(canvas, std::to_string(m.card.rank) + " " + m.card.suit,
                            m.center + cv::Point2f(-40, 0), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                            {0, 255, 255}, 2);
            }
        }
        panels.push_back(labelled(fitWidth(canvas, 240),
                                  "game" + std::to_string(s.game) + " r" + std::to_string(s.round) +
                                  (s.useTemplate ? " (templ)" : " (sift)")));
    }
    cv::imwrite(OUT + "/fig_per_game.png", sideBySide(panels));
    std::cout << "fig_per_game.png\n";
}

// ---- 8. the numbers of the briscola table in the report -------------------
// For every game we look for its briscola inside a real frame of that game and
// we print how well it matches. This is what shows that game4 is hard because
// of the card and not because of the table.
void printBriscolaStats(RoundAnalyzer& sift) {
    struct S { int game; std::string card; int round; double frac; };
    std::vector<S> rows = {{1, "1-clubs", 5, 0.85}, {2, "4-spades", 3, 0.80},
                           {3, "3-cups", 8, 0.75}, {4, "6-coins", 5, 0.70}};
    std::cout << "\n--- briscola of each game, found in a frame of that game ---\n";
    for (auto& s : rows) {
        std::string v = DATA + "/game" + std::to_string(s.game) + "/game" +
                        std::to_string(s.game) + "round" + std::to_string(s.round) + ".mp4";
        cv::Mat f = frameAt(v, s.frac);
        if (f.empty()) continue;
        auto matches = sift.matchFrame(f);
        double score = 0;
        for (auto& m : matches) {
            std::string name = std::to_string(m.card.rank) + "-" + m.card.suit;
            if (name == s.card) score = m.score;
        }
        cv::Mat g;
        cv::cvtColor(f, g, cv::COLOR_BGR2GRAY);
        cv::resize(g, g, cv::Size(), sift.frameScale, sift.frameScale);
        cv::createCLAHE(2.0, cv::Size(8, 8))->apply(g, g);
        std::vector<cv::KeyPoint> fkp;
        cv::SIFT::create(0, 3, 0.04, 10)->detect(g, fkp);
        std::cout << "game" << s.game << " " << s.card
                  << ": score in frame = " << score
                  << ", keypoints in the whole frame = " << fkp.size() << "\n";
    }
}

// ---- 9. the numbers for the coherence chart -------------------------------
void printCoherence(RoundAnalyzer& sift, TemplateAnalyzer& templ, int game) {
    std::cout << "\n--- per round briscola, game" << game << " ---\n";
    for (int r = 1; r <= 20; ++r) {
        std::string v = DATA + "/game" + std::to_string(game) + "/game" + std::to_string(game) +
                        "round" + std::to_string(r) + ".mp4";
        cv::VideoCapture cap(v);
        if (!cap.isOpened()) continue;
        std::vector<FrameData> frames;
        cv::Mat m;
        int i = 0;
        while (true) {
            if (i % 10 != 0) { if (!cap.grab()) break; }
            else {
                if (!cap.read(m)) break;
                FrameData d;
                d.frameNumber = i;
                d.originalFrame = m.clone();
                frames.push_back(d);
            }
            ++i;
        }
        RoundResult a = sift.analyze(frames, r);
        RoundResult b = templ.analyze(frames, r);
        std::cout << "r" << r << " sift=" << a.briscola.rank << a.briscola.suit
                  << " templ=" << b.briscola.rank << b.briscola.suit << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: make_figures <refDir> <dataDir> <outDir> [--coherence <game>]\n";
        return 1;
    }
    DATA = argv[2];
    OUT = argv[3];
    fs::create_directories(OUT);
    cv::setNumThreads(4);

    RoundAnalyzer sift(argv[1]);
    TemplateAnalyzer templ(argv[1]);

    if (argc > 5 && std::string(argv[4]) == "--coherence") {
        printCoherence(sift, templ, std::atoi(argv[5]));
        return 0;
    }

    figReferences();
    figKeypoints();
    printBriscolaStats(sift);
    figMatches();
    figMasks(templ);
    figTemplateSteps(templ);
    figSiftVsTemplate(sift, templ);
    figPerGame(sift, templ);
    std::cout << "done\n";
    return 0;
}
