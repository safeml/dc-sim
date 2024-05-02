build_lib(
  LIBNAME link-monitor
  SOURCE_FILES
    model/link-probe.cc
    model/ipv4-link-probe.cc
    model/ipv4-queue-probe.cc
    model/link-monitor.cc
    helper/link-monitor-helper.cc
  HEADER_FILES
    model/link-probe.h
    model/ipv4-link-probe.h
    model/ipv4-queue-probe.h
    model/link-monitor.h
    helper/link-monitor-helper.h
  LIBRARIES_TO_LINK ${libinternet}
  TEST_SOURCES test/link-monitor-test-suite.cc
)
