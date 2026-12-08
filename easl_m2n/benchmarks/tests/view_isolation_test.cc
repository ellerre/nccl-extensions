#include "../view_isolation.h"
#include <cassert>

int main() {
  // EP4: expert-dominated models fit the duplication budget from version 1.
  assert(chooseViewIsolationAxes(4, 205.76, 16.014, 0.25) == 2);
  assert(chooseViewIsolationAxes(4, 100, 25, 0.25) == 0);
  assert(chooseViewIsolationAxes(4, 100, 0, 0) == 2);
  assert(chooseViewIsolationAxes(4, 120, 10, 0.25) == 2);
  assert(chooseViewIsolationAxes(1, 100, 100, 0.25) == 0);
  assert(chooseViewIsolationAxes(8, 0, 0, 0.25) == 0);
}
