#!/usr/bin/env python3
# stop_gripper_and_clear.py

import sys
import time

# Point this to your DLL wrapper folder (same as your existing project layout)
sys.path.insert(1, "./DLL")
import DobotDllType as dType  # noqa: E402


CON_STR = {
    dType.DobotConnect.DobotConnect_NoError:  "DobotConnect_NoError",
    dType.DobotConnect.DobotConnect_NotFound: "DobotConnect_NotFound",
    dType.DobotConnect.DobotConnect_Occupied: "DobotConnect_Occupied",
}


def _wait_queued(api, last_index: int) -> None:
    """Start queue, block until last_index is executed, then stop queue."""
    if last_index is None or last_index < 0:
        return
    dType.SetQueuedCmdStartExec(api)
    try:
        while last_index > dType.GetQueuedCmdCurrentIndex(api)[0]:
            dType.dSleep(100)
    finally:
        dType.SetQueuedCmdStopExec(api)


def stop_gripper_and_clear(
    port: str = "",
    baud: int = 115200,
    retries: int = 1,
    retry_delay_s: float = 0.3
) -> bool:
    """
    Connect, clear all alarms, stop the gripper (power off & open), then disconnect.

    Returns:
        True on success, False otherwise.
    """
    api = None
    try:
        api = dType.load()

        # Connect (with optional retries)
        state = None
        for attempt in range(1, retries + 1):
            state = dType.ConnectDobot(api, port, baud)[0]
            print(f"[CONNECT] Attempt {attempt}: {CON_STR.get(state, state)}")
            if state == dType.DobotConnect.DobotConnect_NoError:
                break
            if attempt < retries:
                time.sleep(retry_delay_s)

        if state != dType.DobotConnect.DobotConnect_NoError:
            print("[ERROR] Unable to connect to Dobot controller.")
            return False

        # Clear any pending queued commands
        try:
            dType.SetQueuedCmdClear(api)
        except Exception:
            pass

        # 1) Clear alarms
        dType.ClearAllAlarmsState(api)
        print("[CLEAR] All alarms cleared.")

        # 2) Stop gripper
        #    - enable=False turns gripper power off
        #    - closed=False indicates "open" (harmless when powering off)
        last = dType.SetEndEffectorGripper(
            api,
            False,   # enableCtrl -> power OFF
            False,   # gripper state (open)
            isQueued=1
        )[0]
        _wait_queued(api, last)
        print("[GRIPPER] Stopped (power off, open).")

        # Optional tiny settle
        time.sleep(0.2)

        # Done
        dType.DisconnectDobot(api)
        print("[DONE] Disconnected.")
        return True

    except Exception as e:
        print(f"[ERROR] {e}")
        try:
            if api is not None:
                dType.DisconnectDobot(api)
        except Exception:
            pass
        return False


if __name__ == "__main__":
    """
    Usage:
      python stop_gripper_and_clear.py
      python stop_gripper_and_clear.py COM3
      python stop_gripper_and_clear.py /dev/ttyUSB0
    """
    port_arg = sys.argv[1] if len(sys.argv) > 1 else ""
    ok = stop_gripper_and_clear(port=port_arg)
    sys.exit(0 if ok else 1)