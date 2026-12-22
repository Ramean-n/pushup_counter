import unittest
from types import SimpleNamespace

import pushup


def landmark(x=0.0, y=0.0, visibility=1.0, presence=1.0):
    return SimpleNamespace(
        x=x, y=y, visibility=visibility, presence=presence
    )


def pose_landmarks():
    return [landmark(visibility=0.0, presence=0.0) for _ in range(33)]


def set_pose_points(points):
    landmarks = pose_landmarks()
    for name, point in points.items():
        landmarks[int(getattr(pushup.PoseLandmark, name))] = point
    return landmarks


def workout():
    return pushup.Workout(
        source="test",
        capture=None,
        landmarker=None,
        writer=None,
        fps=30.0,
        frame_count=0,
    )


class ArmAnalysisTests(unittest.TestCase):
    def test_uses_visible_left_arm_when_right_is_occluded(self):
        landmarks = set_pose_points({
            "LEFT_SHOULDER": landmark(0.0, 0.0),
            "LEFT_ELBOW": landmark(1.0, 0.0),
            "LEFT_WRIST": landmark(1.0, 1.0),
            "RIGHT_SHOULDER": landmark(0.0, 0.0, visibility=0.1),
            "RIGHT_ELBOW": landmark(1.0, 0.0, visibility=0.1),
            "RIGHT_WRIST": landmark(2.0, 0.0, visibility=0.1),
        })

        left, right, _, _, active = pushup._arm_analysis(landmarks)

        self.assertAlmostEqual(left, 90.0)
        self.assertIsNone(right)
        self.assertEqual(active, "LEFT")

    def test_selects_the_more_reliable_arm(self):
        landmarks = set_pose_points({
            "LEFT_SHOULDER": landmark(0.0, 0.0, visibility=0.6),
            "LEFT_ELBOW": landmark(1.0, 0.0, visibility=0.6),
            "LEFT_WRIST": landmark(1.0, 1.0, visibility=0.6),
            "RIGHT_SHOULDER": landmark(0.0, 0.0, visibility=0.9),
            "RIGHT_ELBOW": landmark(1.0, 0.0, visibility=0.9),
            "RIGHT_WRIST": landmark(2.0, 0.0, visibility=0.9),
        })

        left, right, _, _, active = pushup._arm_analysis(landmarks)

        self.assertAlmostEqual(left, 90.0)
        self.assertAlmostEqual(right, 180.0)
        self.assertEqual(active, "RIGHT")


class CountingTests(unittest.TestCase):
    def complete_rep(self, form_score=100.0):
        current = workout()
        for angle in (160.0, 150.0, 120.0, 100.0, 100.0, 100.0,
                      110.0, 120.0, 140.0, 155.0, 155.0, 155.0):
            pushup.count_pushup(angle, current, form_score)
        return current

    def test_counts_only_a_complete_down_and_up_movement(self):
        current = self.complete_rep()

        self.assertEqual(len(current.reps), 1)
        self.assertEqual(current.reps[0].form, "Good")
        self.assertEqual(current.phase, "UP")

    def test_does_not_count_an_incomplete_push_up(self):
        current = workout()
        for angle in (160.0, 150.0, 140.0, 155.0):
            pushup.count_pushup(angle, current, 100.0)

        self.assertEqual(len(current.reps), 0)
        self.assertEqual(current.incomplete_feedback_frames, 15)

    def test_small_movement_does_not_start_a_rep(self):
        current = workout()
        for angle in (160.0, 154.0, 155.0):
            pushup.count_pushup(angle, current, 100.0)

        self.assertEqual(current.phase, "UP")
        self.assertEqual(len(current.reps), 0)

    def test_does_not_duplicate_a_completed_rep(self):
        current = self.complete_rep()
        pushup.count_pushup(155.0, current, 100.0)

        self.assertEqual(len(current.reps), 1)

    def test_records_incorrect_form_score(self):
        current = self.complete_rep(form_score=50.0)

        self.assertEqual(current.reps[0].form, "Bad")
        self.assertEqual(current.reps[0].form_score, 50.0)


class PostureTests(unittest.TestCase):
    def test_detects_sagging_hips(self):
        landmarks = set_pose_points({
            "LEFT_SHOULDER": landmark(0.2, 0.5),
            "LEFT_HIP": landmark(0.5, 0.65),
            "LEFT_KNEE": landmark(0.65, 0.6),
            "LEFT_ANKLE": landmark(0.8, 0.5),
        })

        feedback, is_good, _ = pushup.check_posture(
            landmarks, preferred_side="LEFT"
        )

        self.assertEqual(feedback, "Raise Your Hips")
        self.assertFalse(is_good)

    def test_detects_raised_hips(self):
        landmarks = set_pose_points({
            "LEFT_SHOULDER": landmark(0.2, 0.5),
            "LEFT_HIP": landmark(0.5, 0.35),
            "LEFT_KNEE": landmark(0.65, 0.4),
            "LEFT_ANKLE": landmark(0.8, 0.5),
        })

        feedback, is_good, _ = pushup.check_posture(
            landmarks, preferred_side="LEFT"
        )

        self.assertEqual(feedback, "Lower Your Hips")
        self.assertFalse(is_good)

    def test_accepts_straight_side_view_alignment(self):
        landmarks = set_pose_points({
            "LEFT_SHOULDER": landmark(0.2, 0.5),
            "LEFT_HIP": landmark(0.5, 0.5),
            "LEFT_KNEE": landmark(0.65, 0.5),
            "LEFT_ANKLE": landmark(0.8, 0.5),
        })

        feedback, is_good, score = pushup.check_posture(
            landmarks, preferred_side="LEFT"
        )

        self.assertEqual(feedback, "Good Form")
        self.assertTrue(is_good)
        self.assertGreaterEqual(score, 75.0)


if __name__ == "__main__":
    unittest.main()
