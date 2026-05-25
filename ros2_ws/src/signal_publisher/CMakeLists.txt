cmake_minimum_required(VERSION 3.8)
project(signal_publisher)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)

install(DIRECTORY bringup 
  DESTINATION share/${PROJECT_NAME}/
)

install(DIRECTORY profiles publishers
  DESTINATION lib/${PROJECT_NAME}/
)

install(PROGRAMS node.py
  DESTINATION lib/${PROJECT_NAME}/
  RENAME signal_publisher
)

install(PROGRAMS
  profiles/__init__.py
  profiles/signal_profile.py
  profiles/sine.py
  profiles/step.py
  publishers/__init__.py
  publishers/signal_publisher.py
  publishers/joint_state.py
  publishers/joint_trajectory.py
  node.py
  DESTINATION lib/${PROJECT_NAME}/
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
