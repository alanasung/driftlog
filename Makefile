CXX := $(shell command -v clang++ 2>/dev/null || command -v g++ 2>/dev/null)
PYTHON3 := python3
VENV := .venv
PY := $(VENV)/bin/python
BUILD := build

WARNINGS := -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
CXXFLAGS := -std=c++17 $(WARNINGS) -fno-exceptions -fno-rtti -Ifirmware/core
CORE_SRC := $(wildcard firmware/core/*.cpp)
CORE_HDR := $(wildcard firmware/core/*.hpp)

.PHONY: all build test test-firmware test-python check-esp32-stubs lint eval demo panel clean

all: build

build: $(BUILD)/driftlog_sim

$(BUILD)/driftlog_sim: $(CORE_SRC) $(CORE_HDR) firmware/targets/native/main.cpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -O2 $(CORE_SRC) firmware/targets/native/main.cpp -o $@

# Sanitizers stay on for the unit tests only; the simulator binary is built as it would ship.
$(BUILD)/test_core: $(CORE_SRC) $(CORE_HDR) firmware/tests/test_core.cpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
		$(CORE_SRC) firmware/tests/test_core.cpp -o $@

$(VENV)/.stamp: requirements.txt
	$(PYTHON3) -m venv $(VENV)
	$(VENV)/bin/pip install --quiet --disable-pip-version-check -r requirements.txt
	@touch $@

test-firmware: $(BUILD)/test_core
	$(BUILD)/test_core

# Type-checks the ESP32 layer against hand-written stubs. This is not a cross-compile.
check-esp32-stubs:
	$(CXX) -std=c++17 $(WARNINGS) -fsyntax-only -x c++ -Ifirmware/core \
		-Ifirmware/targets/esp32/stubs firmware/targets/esp32/driftlog_esp32/driftlog_esp32.ino

test-python: $(VENV)/.stamp build
	$(PY) -m pytest -q

lint: $(VENV)/.stamp
	$(PY) -m ruff check host eval tests
	$(PY) -m mypy

test: test-firmware check-esp32-stubs test-python lint

eval: $(VENV)/.stamp build
	PYTHONPATH=host:eval $(PY) eval/run_eval.py --out results/results.json

demo: $(VENV)/.stamp build
	PYTHONPATH=host $(PY) -m driftlog demo

panel: $(VENV)/.stamp build
	PYTHONPATH=host $(PY) -m driftlog panel

clean:
	rm -rf $(BUILD) $(VENV)
