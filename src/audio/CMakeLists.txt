add_library(air_audio STATIC
    include/air/audio/Mixer.h
    include/air/audio/Output.h
    include/air/audio/Wav.h
    src/Mixer.cpp
    src/Output.cpp
    src/Wav.cpp)
target_include_directories(air_audio PUBLIC include)
target_link_libraries(air_audio PUBLIC air_core)
if(WIN32)
    target_link_libraries(air_audio PRIVATE xaudio2 ole32)
endif()
air_target_defaults(air_audio)
