cmake_minimum_required(VERSION 3.10)
project(briscola CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

include_directories(header ${OpenCV_INCLUDE_DIRS})

set(COMMON_SOURCES
    src/CardFeatureExtractor.cpp
    src/RoundAnalyzer.cpp
    src/CropSiftAnalyzer.cpp
    src/TemplateAnalyzer.cpp
    src/GameAnalyzer.cpp
    src/CSVManager.cpp
)

add_executable(step2
    src/Step2Main.cpp
    ${COMMON_SOURCES}
)
target_link_libraries(step2 ${OpenCV_LIBS} Threads::Threads)

add_executable(step3
    src/Step3Main.cpp
    ${COMMON_SOURCES}
)
target_link_libraries(step3 ${OpenCV_LIBS})

# scores our results.csv against the ground truth. only reads csv so no opencv.
add_executable(evaluate
    src/EvaluateMain.cpp
)

# draws the detected cards on one frame per round, the 80 output images.
add_executable(render_outputs
    src/RenderOutputs.cpp
    ${COMMON_SOURCES}
)
target_link_libraries(render_outputs ${OpenCV_LIBS} Threads::Threads)

# makes the figures of the report.
add_executable(make_figures
    src/MakeFigures.cpp
    ${COMMON_SOURCES}
)
target_link_libraries(make_figures ${OpenCV_LIBS})
