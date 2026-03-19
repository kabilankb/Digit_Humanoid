"""Download Digit V4 USD asset from Nucleus to local directory.

Usage:
    python scripts/download_asset.py

This downloads the digit_v4.usd and all referenced meshes/materials
to nwaves_digit/assets/digit_v4/ for offline use.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import omni.client
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

REMOTE_PATH = f"{ISAAC_NUCLEUS_DIR}/Robots/Agility/Digit/digit_v4.usd"
LOCAL_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "digit_v4")
LOCAL_USD = os.path.join(LOCAL_DIR, "digit_v4.usd")

os.makedirs(LOCAL_DIR, exist_ok=True)

print(f"Nucleus asset root: {ISAAC_NUCLEUS_DIR}")
print(f"Remote path: {REMOTE_PATH}")
print(f"Local path:  {LOCAL_DIR}")


def download_recursive(remote_dir, local_dir):
    """Download all files from a Nucleus directory recursively."""
    result, entries = omni.client.list(remote_dir)
    if result != omni.client.Result.OK:
        print(f"  Could not list {remote_dir}: {result}")
        return

    for entry in entries:
        remote_file = f"{remote_dir}/{entry.relative_path}"
        local_file = os.path.join(local_dir, entry.relative_path)

        if entry.flags & omni.client.ItemFlags.CAN_HAVE_CHILDREN:
            os.makedirs(local_file, exist_ok=True)
            download_recursive(remote_file, local_file)
        else:
            os.makedirs(os.path.dirname(local_file), exist_ok=True)
            result, _, content = omni.client.read_file(remote_file)
            if result == omni.client.Result.OK:
                with open(local_file, "wb") as f:
                    f.write(memoryview(content))
                print(f"  Downloaded: {entry.relative_path}")
            else:
                print(f"  Failed: {entry.relative_path} ({result})")


# First download the main USD
print("\nDownloading digit_v4.usd...")
result, _, content = omni.client.read_file(REMOTE_PATH)
if result == omni.client.Result.OK:
    with open(LOCAL_USD, "wb") as f:
        f.write(memoryview(content))
    print(f"  Saved: {LOCAL_USD}")
else:
    print(f"  Failed to download: {result}")
    simulation_app.close()
    sys.exit(1)

# Download entire Digit directory (meshes, materials, etc.)
REMOTE_DIR = f"{ISAAC_NUCLEUS_DIR}/Robots/Agility/Digit"
print(f"\nDownloading referenced assets from {REMOTE_DIR}...")
download_recursive(REMOTE_DIR, LOCAL_DIR)

print(f"\nDone! Assets saved to: {os.path.abspath(LOCAL_DIR)}")
print("The environment will now use the local USD automatically.")

simulation_app.close()
