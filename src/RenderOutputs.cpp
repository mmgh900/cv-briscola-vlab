//
//  Author: Mahdi Gheysari
//


// One output image per round, they want an output image for every video.
// We take the frame where we find the most cards and draw on it.

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "RoundAnalyzer.hpp"
namespace fs = std::filesystem;

namespace {

struct Answer { std::string north, south, briscola, leader, winner, points; };

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::map<int, Answer> readAnswers(const std::string& path) {
    std::map<int, Answer> out;
    std::ifstream in(path);
    if (!in) return out;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        std::vector<std::string> f;
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, ',')) f.push_back(trim(c));
        if (f.size() < 10) continue;
        int round = 0;
        try { round = std::stoi(f[0]); } catch (...) { continue; }
        Answer a;
        a.north = f[1] + " " + f[2];
        a.south = f[3] + " " + f[4];
        a.briscola = f[5] + " " + f[6];
        a.leader = f[7];
        a.winner = f[8];
        a.points = f[9];
        out[round] = a;
    }
    return out;
}

int roundNumber(const fs::path& p) {
    std::string stem = p.stem().string(), last;
    for (size_t i = 0; i < stem.size();) {
        if (std::isdigit((unsigned char)stem[i])) {
            std::string run;
            while (i < stem.size() && std::isdigit((unsigned char)stem[i])) run += stem[i++];
            last = run;
        } else ++i;
    }
    return last.empty() ? -1 : std::stoi(last);
}

void banner(cv::Mat& img, const std::vector<std::string>& lines) {
    int h = 34 * (int)lines.size() + 16;
    cv::rectangle(img, {0, 0}, {img.cols, h}, {0, 0, 0}, cv::FILLED);
    for (size_t i = 0; i < lines.size(); ++i)
        cv::putText(img, lines[i], {12, 30 + 34 * (int)i}, cv::FONT_HERSHEY_SIMPLEX,
                    0.8, {255, 255, 255}, 2);
}

}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: render_outputs <referenceDir> <gameVideoDir> <outDir> [results.csv]\n";
        return 1;
    }
    const std::string outDir = argv[3];
    fs::create_directories(outDir);
    std::map<int, Answer> answers;
    if (argc > 4) answers = readAnswers(argv[4]);

    std::vector<fs::path> clips;
    for (const auto& e : fs::directory_iterator(argv[2])) {
        std::string ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        if (ext == ".mp4" || ext == ".mov" || ext == ".avi") clips.push_back(e.path());
    }
    std::sort(clips.begin(), clips.end(),
              [](const fs::path& a, const fs::path& b) { return roundNumber(a) < roundNumber(b); });

    RoundAnalyzer analyzer(argv[1]);
    cv::setNumThreads(2);

    for (const auto& clip : clips) {
        int round = roundNumber(clip);
        cv::VideoCapture cap(clip.string());
        if (!cap.isOpened()) { std::cerr << "cannot open " << clip << "\n"; continue; }
        int total = (int)cap.get(cv::CAP_PROP_FRAME_COUNT);

        cv::Mat bestFrame;
        std::vector<RoundAnalyzer::CardMatch> bestMatches;
        for (double frac : {0.45, 0.60, 0.75, 0.90}) {
            int idx = std::min(total - 1, std::max(0, (int)(total * frac)));
            cap.set(cv::CAP_PROP_POS_FRAMES, idx);
            cv::Mat frame;
            if (!cap.read(frame) || frame.empty()) continue;
            auto m = analyzer.matchFrame(frame);
            if (bestFrame.empty() || m.size() > bestMatches.size()) {
                bestMatches = m;
                bestFrame = frame.clone();
            }
        }
        if (bestFrame.empty()) { std::cerr << "no frame for " << clip << "\n"; continue; }

        cv::Mat canvas;
        cv::resize(bestFrame, canvas, cv::Size(), analyzer.frameScale, analyzer.frameScale);
        for (const auto& m : bestMatches) {
            std::vector<cv::Point> poly;
            for (const auto& p : m.quad) poly.push_back(cv::Point((int)p.x, (int)p.y));
            cv::polylines(canvas, poly, true, {0, 255, 0}, 3);
            std::string label = std::to_string(m.card.rank) + " " + m.card.suit;
            cv::putText(canvas, label, m.center + cv::Point2f(-40, 0),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, {0, 255, 255}, 2);
        }

        std::vector<std::string> lines;
        lines.push_back(clip.stem().string());
        auto it = answers.find(round);
        if (it != answers.end()) {
            lines.push_back("N: " + it->second.north + "   S: " + it->second.south);
            lines.push_back("briscola: " + it->second.briscola +
                            "   leader: " + it->second.leader);
            lines.push_back("winner: " + it->second.winner + "   points: " + it->second.points);
        }
        banner(canvas, lines);

        std::string outPath = outDir + "/" + clip.stem().string() + ".png";
        cv::imwrite(outPath, canvas);
        std::cout << "wrote " << outPath << " (" << bestMatches.size() << " cards)" << std::endl;
    }
    return 0;
}
