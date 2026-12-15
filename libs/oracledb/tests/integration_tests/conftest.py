"""Enforce test execution for explicitly selected qualification cases."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--require-oracle-integration",
        action="store_true",
        help="Fail if any selected Oracle integration case skips or xfails.",
    )


class _RequiredIntegration:
    def __init__(self):
        self.selected = set()
        self.passed = set()
        self.skipped = set()
        self.collection_skipped = False

    def pytest_collection_finish(self, session):
        self.selected = {item.nodeid for item in session.items}

    def pytest_collectreport(self, report):
        self.collection_skipped |= report.skipped

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skipped.add(report.nodeid)
        if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
            self.passed.add(report.nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        if exitstatus != pytest.ExitCode.OK:
            return
        missing = (self.selected - self.passed) | self.skipped
        if self.selected and not missing and not self.collection_skipped:
            return
        terminal = session.config.pluginmanager.get_plugin("terminalreporter")
        if terminal is not None:
            terminal.write_line("Required qualification cases did not pass:")
            if self.collection_skipped:
                terminal.write_line("  At least one module skipped during collection.")
            for nodeid in sorted(missing):
                terminal.write_line(f"  {nodeid}")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_configure(config):
    if config.getoption("--require-oracle-integration"):
        config.pluginmanager.register(_RequiredIntegration())
