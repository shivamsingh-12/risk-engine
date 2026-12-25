#Production executables (Phase 14)
add_executable(qre_run qre_run.cpp)
target_link_libraries(qre_run PRIVATE qre qre_warnings)

#Streaming risk over WebSocket (Phase 22)
find_package(Threads REQUIRED)
add_executable(qre_stream qre_stream.cpp)
target_link_libraries(qre_stream PRIVATE qre qre_warnings Threads::Threads)

#Risk service over HTTP/JSON with Prometheus metrics (Phase 27), and its load generator
add_executable(qre_serve qre_serve.cpp)
target_link_libraries(qre_serve PRIVATE qre qre_warnings Threads::Threads)
add_executable(qre_load qre_load.cpp)
target_link_libraries(qre_load PRIVATE qre qre_warnings Threads::Threads)

#Fixed workloads for the CI performance gate, tools/perf_gate.py (Phase 39)
add_executable(qre_perf qre_perf.cpp)
target_link_libraries(qre_perf PRIVATE qre qre_warnings)
