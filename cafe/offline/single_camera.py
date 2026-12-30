from cafe.core.tracking.common import run
from cafe.core.tracking.step import make_step

if __name__ == "__main__":
    run("pose_tracking_lstm", make_step)
