"""A session's toolset selection made while a forced plugin rediscovery runs must still see plugin toolsets.

``discover_and_load(force=True)`` unloads every plugin, then loads them again, and marks the manager
discovered when the sweep starts. A reader that trusted that flag without waiting for the sweep saw the
plugin toolsets as absent, and a session built then froze a tool list with no plugin tools in it.
"""

import threading

import hermes_yaml as yaml

from hermes_cli import plugins as plugins_mod


def _write_slow_tool_plugin(home, gate_path):
    plugin_dir = home / "plugins" / "racetool"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "racetool", "version": "0.1.0"}),
                                            encoding="utf-8")
    # register() blocks while the gate file exists, holding the sweep between unload and re-register.
    (plugin_dir / "__init__.py").write_text(
        "import os, time\n"
        "def register(ctx):\n"
        f"    while os.path.exists({str(gate_path)!r}):\n"
        "        time.sleep(0.01)\n"
        "    ctx.register_tool(name='racetool_ping', toolset='racetool',\n"
        "                      schema={'name': 'racetool_ping', 'description': 'ping',\n"
        "                              'parameters': {'type': 'object', 'properties': {}}},\n"
        "                      handler=lambda args, **kw: 'pong')\n",
        encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["racetool"]}}), encoding="utf-8")


def test_plugin_toolsets_read_during_forced_rediscovery_are_not_dropped(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    gate = tmp_path / "hold-register"
    _write_slow_tool_plugin(home, gate)
    monkeypatch.setenv("HERMES_HOME", str(home))

    plugins_mod.discover_plugins()
    manager = plugins_mod.get_plugin_manager()
    assert "racetool" in plugins_mod.get_plugin_toolset_keys_nowait()

    gate.touch()
    sweep = threading.Thread(target=plugins_mod.discover_plugins, kwargs={"force": True}, daemon=True)
    sweep.start()
    try:
        # Wait until the forced sweep has unloaded the plugin and is parked inside its register().
        for _ in range(500):
            if manager._discovered and not manager._plugin_tool_names and sweep.is_alive():
                break
            threading.Event().wait(0.01)
        assert sweep.is_alive() and not manager._plugin_tool_names, "sweep did not reach its midpoint"

        seen: list[set[str]] = []
        reader = threading.Thread(target=lambda: seen.append(plugins_mod.get_plugin_toolset_keys_nowait()),
                                  daemon=True)
        reader.start()
        reader.join(timeout=0.5)  # still blocked here means it waits for the sweep, as it should
        gate.unlink()
        reader.join(timeout=30)
    finally:
        if gate.exists():
            gate.unlink()
        sweep.join(timeout=30)

    assert seen, "toolset read never returned"
    assert "racetool" in seen[0], f"plugin toolset dropped from a read made mid-rediscovery: {seen[0]}"
