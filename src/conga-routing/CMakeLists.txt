build_lib(
  LIBNAME conga-routing
  SOURCE_FILES
    helper/ipv4-conga-routing-helper.cc
    model/ipv4-conga-routing.cc
    model/ipv4-conga-tag.cc
  HEADER_FILES
    helper/ipv4-conga-routing-helper.h
    model/ipv4-conga-routing.h
    model/ipv4-conga-tag.h
  LIBRARIES_TO_LINK ${libinternet}
  TEST_SOURCES test/ipv4-conga-routing-test-suite.cc
)
