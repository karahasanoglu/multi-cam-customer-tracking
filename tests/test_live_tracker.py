import unittest

import numpy as np

from cafe.analysis.live_direct import DirectView, STAFF_WAIT, StaffLooks
from cafe.core.multicam import live_tracker as lt
from cafe.core.multicam.tracklet_ids import ObsCol, RowCol


class _Overlap:
    """Kamera izi modeli yerine: kutu örtüşmesi yüksekse aynı kişi."""

    def predict_proba(self, x):
        p = np.where(x[:, 7] > .5, .99, .001)
        return np.stack([1 - p, p], 1)


class _Known:
    """Kişi seçici yerine: iz geçmişi bu kişiyi gösteriyorsa ya da aynı yerdeyse aynı kişi."""

    def predict_proba(self, x):
        p = np.where((np.nan_to_num(x[:, 19]) > .5) | (np.nan_to_num(x[:, 6]) > .5), .99, .001)
        return np.stack([1 - p, p], 1)


def _frame(frame, people, local=lambda c, k: k):
    """İki kamera, her kişi iki kamerada da görünür ve 3B'de uyuşur."""
    obs, emb = [], []
    for c in (1, 2):
        for k in people:
            row = np.zeros(len(ObsCol))
            row[[ObsCol.FRAME, ObsCol.CAM, ObsCol.LOCAL]] = frame, c, local(c, k)
            row[3:7] = 300 * k, 100, 300 * k + 100, 400
            row[ObsCol.VIS], row[ObsCol.NEAR], row[ObsCol.TABLE] = 1, 9, -1
            row[ObsCol.FX] = row[ObsCol.FY] = np.nan
            obs.append(row)
            emb.append(np.eye(8)[k])
    rows = []
    for a in people:
        for b in people:
            r = np.zeros(len(RowCol))
            r[:7] = frame, 1, local(1, a), 2, local(2, b), 1 if a == b else -1, 1
            r[[RowCol.X, RowCol.Y]] = 3 * a, 0
            rows.append(r)
    kp = np.zeros((len(obs), 17, 3), np.float32)
    kp[..., 2] = 1
    kp[..., 0] = np.array([(o[3] + o[5]) / 2 for o in obs])[:, None]
    kp[..., 1] = 200
    return obs, kp, np.array(emb, np.float32), rows


def _tracker():
    p = np.array([[100., 0, 0, 50], [0, 100, 0, 200], [0, 0, 0, 1]])
    return lt.LivePeople([1, 2], {1: p, 2: p}, (_Overlap(), _Known(), None))


class LivePeopleTests(unittest.TestCase):
    def run_frames(self, tracker, frames):
        found = {}
        for f, people, local in frames:
            for g, numbers in tracker.update(f, f / 5, *_frame(f, people, local))[0]:
                found[g] = numbers.tolist()
        return found

    def test_startup_is_published_at_once_and_numbers_agree_across_cameras(self):
        t, same = _tracker(), lambda c, k: k
        early = self.run_frames(t, [(f, (1, 2), same) for f in range(1, lt.WARM)])
        self.assertEqual(early, {})
        found = self.run_frames(t, [(f, (1, 2), same) for f in range(lt.WARM, lt.WARM + 10)])
        self.assertEqual(sorted(found), list(range(1, lt.WARM + 10)))
        self.assertEqual(len({tuple(v) for v in found.values()}), 1)
        a, b, c, d = found[1]
        self.assertEqual((a, b), (c, d))
        self.assertNotEqual(a, b)

    def test_local_track_ids_of_the_old_tracker_do_not_matter(self):
        t = _tracker()
        found = self.run_frames(t, [(f, (1, 2), lambda c, k, f=f: 10 * f + k) for f in range(1, 40)])
        self.assertEqual(len({tuple(v) for v in found.values()}), 1)

    def test_newcomer_gets_a_new_number(self):
        t, same = _tracker(), lambda c, k: k
        found = self.run_frames(t, [(f, (1, 2) if f < 25 else (1, 2, 3), same) for f in range(1, 35)])
        old, new = set(found[24]), found[34]
        self.assertEqual(len(old), 2)
        self.assertNotIn(new[2], old)
        self.assertEqual(new[2], new[5])

    def test_number_that_jumps_to_a_stranger_is_handed_over(self):
        p = lt.People([1, 2], {}, None)
        p.f = 50
        old, new = lt._Person(1, 0), lt._Person(2, 9)
        old.n, new.n, new.pos = 40, 2, np.array([3., 0])
        old.path, old.looks = [(47, np.zeros(2))], [(40, {1: [np.eye(8)[0]] * 3})]
        groups = {1: [0], 2: [1]}
        self.assertTrue(p._jumped(old, new, np.eye(8)[[1, 1]], [1, 2], groups))
        self.assertFalse(p._jumped(old, new, np.eye(8)[[0, 0]], [1, 2], groups))     # aynı görünüş
        new.pos = np.array([.3, 0])
        self.assertFalse(p._jumped(old, new, np.eye(8)[[1, 1]], [1, 2], groups))     # sıçrama yok

    def test_short_clip_is_flushed_and_empty_frames_are_accepted(self):
        t = _tracker()
        for f in range(1, 5):
            self.assertEqual(t.update(f, f / 5, *_frame(f, (1,) if f != 2 else ())), ([], []))
        for found in map(dict, t.flush()):
            self.assertEqual([len(found[f]) for f in range(1, 5)], [2, 0, 2, 2])

    def test_final_numbers_come_once_per_frame_in_order(self):
        t, frames = _tracker(), []
        for f in range(1, 80):
            fixed = t.update(f, f / 5, *_frame(f, (1, 2)))[1]
            self.assertTrue(all(g <= f - lt.LOOK for g, _ in fixed))
            frames += [g for g, _ in fixed]
        frames += [g for g, _ in t.flush()[1]]
        self.assertEqual(frames, list(range(1, 80)))


class DelayTests(unittest.TestCase):
    def test_a_number_that_comes_back_is_not_shown_as_changed(self):
        d, none = lt.Delay(lambda g: g), np.zeros(0, int)
        o = np.zeros((1, len(ObsCol)))
        o[0, [ObsCol.CAM, ObsCol.LOCAL, ObsCol.VIS]] = 1, 7, .4
        for f in range(1, 61):
            d.add(f, o, [2 if 30 <= f < 40 else 1], none, none, none, none.astype(float))
        self.assertEqual({int(g[0]) for _, g in d.take(0, end=True)}, {1})

    def test_cameras_that_agree_in_3d_share_the_number(self):
        d = lt.Delay(lambda g: g)
        o = np.zeros((2, len(ObsCol)))
        o[:, ObsCol.CAM], o[:, ObsCol.LOCAL] = (1, 2), 1
        for f in range(1, 61):
            d.add(f, o, [1, 2 if f % 2 else 1], np.array([0]), np.array([1]), np.ones(1), np.ones(1))
        self.assertEqual({tuple(g.tolist()) for _, g in d.take(0, end=True)}, {(1, 1)})

    def test_memory_stays_bounded(self):
        t = lt.CameraTracker(_Overlap(), 8)
        kp, one = np.ones((1, 17, 3)), np.ones(1)
        for f in range(1, 2 * lt.MAX_TRACKS + 100):
            box = np.array([[f * 200., 0, f * 200 + 100, 100]])
            self.assertEqual(t.update(f, box, kp, np.ones((1, 8)), one, one * 0).tolist(), [f])
            self.assertLessEqual(t.n, lt.MAX_TRACKS + 1)


class DirectViewTests(unittest.TestCase):
    def test_lookup_follows_merges_and_waits_for_pending_rows(self):
        v = DirectView()
        self.assertEqual(v.lookup(0, 1, 1, 5), (0, "pending"))
        v.update(1, [1, 2], {}, [False, False])
        self.assertEqual(v.lookup(1, 1, 1, 5), (2, "direct"))
        v.update(2, [1, 1], {2: 1}, [False, False])
        self.assertEqual(v(1, 1, 1, 5), 1)

    def test_final_numbers_replace_the_quick_ones(self):
        v = DirectView()
        v.update(1, [1, 2], {}, [False, False])
        v.fix(1, 0, [1, 3])
        self.assertEqual((v(1, 1, 1, 5), v.fixed), (3, 1))

    def test_guest_leaning_on_the_counter_is_not_staff(self):
        at_counter = ([1] * 40, {}, [True] * 40)
        for registered, cams, known, expected in ((True, [1, 2, 3, 4] * 10, set(), set()),
                                                  (True, [1, 2] * 20, set(), set()),      # görünüşü uymuyor: henüz erken
                                                  (True, [1, 2, 3, 4] * 10, {1}, {1}),    # görünüşü kayda uyuyor
                                                  (False, [1, 2, 3, 4] * 10, set(), {1})):
            v = DirectView(registered)
            v.known = known
            v.update(1, *at_counter, cams)
            self.assertEqual(v.staff, expected)
        v = DirectView(True)                                            # az kameradan, uzun süre görünen personel
        for frame in range(1, STAFF_WAIT + 1):                          # iki kamera süreyi kısaltmaz
            self.assertEqual(v.staff, set())
            v.update(frame, [1, 1], {}, [True, True], [1, 2])
        self.assertEqual(v.staff, {1})

    def test_staff_is_decided_over_the_whole_life_of_a_number(self):
        v = DirectView()
        v.update(1, [1] * 20 + [2] * 40, {}, [True] * 20 + [False] * 40)
        self.assertEqual(v.staff, set())
        v.update(2, [1] * 10, {}, [True] * 10)
        self.assertEqual(v.staff, {1})


class SameTableTests(unittest.TestCase):
    """Aynı masadakiler her kamerada aynı kişilerdir."""

    def run_rule(self, rows, frames=40, age=200, seen=(), clarity=1., numbers=False, young=()):
        """rows: (kamera, numara, masa, orta x); kişinin yeri ilk satırındaki x'tir, kameralar aynı yerden bakar."""
        people = lt.People([1, 2, 3], {c: np.eye(3, 4) for c in (1, 2, 3)}, None)
        for c, g, t, x in rows:
            if g not in people.people:
                people.people[g] = lt._Person(g, 0.)
                people.people[g].pos, people.people[g].n = np.array([x, 0.]), age
                people.shown[g] = sum(r[1] == g for r in rows)
        o = np.zeros((len(rows), 17))
        for i, (c, g, t, x) in enumerate(rows):
            o[i, [lt.ObsCol.CAM, lt.ObsCol.X1, lt.ObsCol.X2, lt.ObsCol.TABLE]] = c, x - 50, x + 50, t
        cam, out = o[:, 1].astype(int), np.array([r[1] for r in rows])
        for g in seen:                                  # net görülmüş kişiler
            people.people[g].gallery = {1: [np.eye(4)[0]] * 5}
        for g in young:
            people.people[g].n = young[g]
        people.clarity = {(c, 1): clarity for c in (1, 2, 3)}
        for people.f in range(1, frames + 1):
            people._same_table(o, cam, out, [1] * len(rows))
        return out.tolist() if numbers else people.alias

    def test_missing_person_of_the_table_takes_the_extra_number(self):
        rows = [(1, 8, 2, 300), (2, 8, 2, 300), (1, 9, 2, 600), (2, 9, 2, 600), (3, 9, 2, 600), (3, 23, 2, 310)]
        self.assertEqual(self.run_rule(rows), {23: 8})

    def test_numbers_seen_together_stay_apart(self):
        rows = [(1, 8, 2, 300), (2, 8, 2, 300), (2, 23, 2, 310), (3, 23, 2, 310)]
        self.assertEqual(self.run_rule(rows), {})

    def test_number_born_on_a_ghost_box_gives_the_seat_back(self):
        rows = [(1, 8, 2, 300), (2, 8, 2, 300), (2, 31, 2, 310), (3, 31, 2, 310)]    # kamera 2'deki 31 hayalet kutu
        for clarity, age, expected in ((.03, 50, 8), (1., 50, 31), (.03, 200, 31)):   # gerçek kutu ya da eski numara: kalır
            self.assertEqual(self.run_rule(rows, seen=(8,), clarity=clarity, numbers=True, young={31: age}),
                             [8, 8, 31, expected])

    def test_other_place_at_the_table_stays_apart(self):
        rows = [(1, 8, 2, 300), (2, 8, 2, 300), (3, 23, 2, 600)]
        self.assertEqual(self.run_rule(rows), {})

    def test_short_look_is_not_enough(self):
        rows = [(1, 8, 2, 300), (2, 8, 2, 300), (3, 23, 2, 310)]
        self.assertEqual(self.run_rule(rows, frames=20), {})

    def test_neighbour_table_needs_an_old_number_at_the_same_place(self):
        rows = [(1, 5, 6, 300), (2, 5, 6, 300), (3, 21, 7, 310)]
        self.assertEqual(self.run_rule(rows), {21: 5})
        self.assertEqual(self.run_rule(rows, age=30), {})
        self.assertEqual(self.run_rule(rows[:2] + [(3, 21, 7, 380)]), {})


class BuriedBoxTests(unittest.TestCase):
    def shown(self, vis):
        """Tek kamerada 60 kare süren yeni numara 31."""
        delay, out = lt.Delay(lambda g: g), []
        o = np.zeros((1, max(lt.ObsCol) + 1))
        o[0, [lt.ObsCol.CAM, lt.ObsCol.LOCAL, lt.ObsCol.VIS]] = 7, 16, vis
        none = np.zeros(0, int)
        for f in range(1, 61):
            delay.add(f, o, [31], none, none, np.zeros(0), np.zeros(0))
            out += delay.take(f)
        return {int(g[0]) for _, g in out}

    def test_box_buried_under_someone_else_is_not_drawn(self):
        self.assertEqual(self.shown(.03), {0})
        self.assertEqual(self.shown(.3), {31})      # kısmen kapalı gerçek kişi çizilir


class RedrawTests(unittest.TestCase):
    """Sırada öndeki kişi 2 yazıyor ama 3; arkasındaki kapalı kutular 3 ve hiç net görülmemiş 33."""

    def redraw(self, numbers, missing=8):
        delay = lt.Delay(lambda g: g)
        delay.frames = [(5, np.array([10 ** 9 + k for k in (15, 18, 16)]), np.array(numbers))]
        delay.done = 0
        delay.redraw([((10, 15), 2, 3, [33], missing)])
        return delay.frames[0][2].tolist()

    def test_wrong_number_is_corrected_only_on_the_screen(self):
        self.assertEqual(self.redraw([2, 3, 33]), [3, 2, 8])
        self.assertEqual(self.redraw([3, 2, 33]), [3, 2, 8])          # ikinci kez: değişmez
        self.assertEqual(self.redraw([2, 7, 33]), [3, 7, 2])

    def test_second_box_of_the_hidden_person_is_not_drawn(self):
        self.assertEqual(self.redraw([2, 3, 33], missing=2), [3, 2, 0])

    def test_other_people_are_untouched(self):
        self.assertEqual(self.redraw([4, 3, 33]), [4, 3, 33])


class LeapTests(unittest.TestCase):
    def pair(self, distance, look):
        """1 numaralı kişi 10. karede ayrılmış; 2 numara `distance` metre ötede, `look` görünüşüyle doğmuş."""
        people = lt.People([1], {1: np.eye(3, 4)}, None)
        old, new = lt._Person(1, 0.), lt._Person(2, 2.)
        old.path = [(f, np.zeros(2)) for f in range(1, 11)]
        old.looks = [(10, {1: [np.eye(4)[0]] * 5})]
        new.path, new.n = [(11, np.array([distance, 0.]))], 5
        new.gallery = {} if look is None else {1: [np.eye(4)[look]]}
        people.people = {1: old, 2: new}
        return people

    def test_far_and_different_person_is_not_merged(self):
        self.assertTrue(self.pair(3., 1)._strangers(1, 2, True))

    def test_same_look_or_same_place_is_merged(self):
        self.assertFalse(self.pair(3., 0)._strangers(1, 2, True))
        self.assertFalse(self.pair(.5, 1)._strangers(1, 2, True))

    def test_unseen_person_waits_but_not_forever(self):
        people = self.pair(3., None)
        self.assertTrue(people._strangers(1, 2, False))
        people.people[2].n = lt.LEAP_WAIT
        self.assertFalse(people._strangers(1, 2, False))


class SamePersonTests(unittest.TestCase):
    def people(self, far=0.):
        """1 ve 2 numara: farklı kameralarda, aralarında `far` metre."""
        people = lt.People([1, 2, 3], {c: np.eye(3, 4) for c in (1, 2, 3)}, None)
        for g, x in ((1, 0.), (2, far)):
            people.people[g] = lt._Person(g, 0.)
            people.people[g].pos = np.array([x, 0.])
        people.people[1].n, people.people[2].n = 100, 20
        people.people[1].path = [(1, np.zeros(2))]
        people.people[2].path = [(80, np.array([far, 0.]))]
        people.next = 3
        return people

    def test_two_numbers_on_one_spot_become_the_older(self):
        people = self.people(.2)
        for people.f in range(101, 151):
            out = np.array([1, 1, 2])
            people._same_spot(np.array([1, 2, 3]), out, [1, 1, 1])
            if 2 not in people.people:
                break
        self.assertEqual(out.tolist(), [1, 1, 1])

    def test_neighbours_and_people_seen_together_stay_apart(self):
        for far, cam in ((1., [1, 2, 3]), (.2, [1, 2, 2])):
            people = self.people(far)
            for people.f in range(101, 251):
                people._same_spot(np.array(cam), np.array([1, 1, 2]), [1, 1, 1])
            self.assertIn(2, people.people)

    def moved(self, people, cams):
        """1 numaralı izlerin hepsi bir karede 2 numaraya geçer."""
        people.f = 100
        people.held = {(c, 7): [(f, 1) for f in range(60, 100)] for c in cams}
        out = np.full(len(cams), 2)
        people._keep_number(cams, [7] * len(cams), out)
        return out.tolist()

    def test_number_that_changes_in_every_camera_is_kept(self):
        self.assertEqual(self.moved(self.people(), [1, 2]), [1, 1])

    def test_one_camera_or_a_newcomer_elsewhere_is_not_enough(self):
        self.assertEqual(self.moved(self.people(), [1]), [2])
        people = self.people(3.)
        people.people[1].path = [(79, np.zeros(2))]     # eski kişi 3 m ötede; yeninin görünüşü bilinmiyor
        self.assertEqual(self.moved(people, [1, 2]), [2, 2])


class CameraCheckTests(unittest.TestCase):
    """Üç kamera; herkesin görünüşü kamera izinin numarasındadır (iz 1 = birinci kişi)."""

    def run_check(self, tracks, rounds=3):
        """tracks: [(kamera, iz, şu anki numara)]. Dönüş: (kişiler, son numaralar)."""
        people = lt.People([1, 2, 3], {c: np.eye(3, 4) for c in (1, 2, 3)}, None)
        for g in sorted({g for *_, g in tracks}):
            people.people[g] = lt._Person(g, 0.)
            for c, t, h in tracks:
                if h == g:
                    people.people[g].views[c] = None
        people.next = 9
        keys = [(c, t) for c, t, _ in tracks]
        people.looks_of = {k: [(f, np.eye(8)[k[1]], 100. * k[1], 50.) for f in range(80, 100)] for k in keys}
        who, people.f = [people.people[g] for *_, g in tracks], 100
        for _ in range(rounds):
            people._check_cameras(np.array([c for c, *_ in tracks]), who, keys)
        out = np.array([x.id for x in who])
        people._retire(out)
        return people, out.tolist()

    def test_people_swapped_in_one_camera_are_put_back(self):
        tracks = [(1, 1, 1), (2, 1, 1), (3, 1, 2), (1, 2, 2), (2, 2, 2), (3, 2, 1)]
        people, out = self.run_check(tracks)
        self.assertEqual(out, [1, 1, 1, 2, 2, 2])
        self.assertGreater(people.fixed[2, 1], people.f)     # 3B kanıt bu kararı hemen geri çeviremez

    def test_number_seen_only_in_one_camera_joins_the_person(self):
        people, out = self.run_check([(1, 1, 1), (2, 1, 1), (3, 1, 5)])
        self.assertEqual(out, [1, 1, 1])
        self.assertNotIn(5, people.people)

    def test_correct_numbers_and_a_single_sighting_change_nothing(self):
        right = [(1, 1, 1), (2, 1, 1), (3, 1, 1), (1, 2, 2), (2, 2, 2), (3, 2, 2)]
        self.assertEqual(self.run_check(right)[1], [1, 1, 1, 2, 2, 2])
        self.assertEqual(self.run_check([(1, 1, 1), (2, 1, 1), (3, 1, 5)], rounds=1)[1], [1, 1, 5])

    def test_stranger_in_one_camera_keeps_the_own_number(self):
        self.assertEqual(self.run_check([(1, 1, 1), (2, 1, 1), (3, 4, 5)])[1], [1, 1, 5])


class StuckNumberTests(unittest.TestCase):
    """1 numara eskiden üç kamerada A kişisiydi; şimdi yalnız kamera 1'de B kişisinde, A ise 2 numarayla dolaşıyor."""

    def numbers(self, stuck_look, rounds=lt.STUCK_TIMES, own=None):
        """own: B'nin kamera 1'de az önce taşıdığı, kamera 2'de hâlâ taşıdığı numara."""
        people, a, b = lt.People([1, 2, 3, 4], {c: np.eye(3, 4) for c in (1, 2, 3, 4)}, None), np.eye(8)[0], np.eye(8)[1]
        for g, n in ((1, 500), (2, 60)):
            people.people[g] = lt._Person(g, 0.)
            people.people[g].n = n
        people.f, look = 600, {"A": a, "B": b}[stuck_look]
        for c in (2, 3, 4):
            people.past[1, c] = [30, 30 * a, [(300, a)] * 5]
            people.past[2, c] = [10, 10 * a, [(595, a)] * 5]
        people.past[1, 1] = [10, 10 * look, [(595, look)] * 5]
        cams = np.array([1, 2, 3, 4])
        who, boxes = [people.people[g] for g in (1, 2, 2, 2)], [[100., 100., 200., 300.]] * 4
        if own:
            people.people[own] = lt._Person(own, 0.)
            people.people[own].views[1] = (7, [105., 100., 205., 300.], 590)
            who, cams, boxes = who + [people.people[own]], np.append(cams, 2), boxes + [[500., 100., 600., 300.]]
        for _ in range(rounds):
            people._free_stuck(cams, cams, who, boxes)
        return [x.id for x in who]

    def test_old_number_returns_to_its_person(self):
        self.assertEqual(self.numbers("B"), [2, 1, 1, 1])

    def test_the_other_person_gets_the_own_number_back(self):
        self.assertEqual(self.numbers("B", own=6), [6, 1, 1, 1, 6])

    def test_waits_for_repeated_evidence(self):
        self.assertEqual(self.numbers("B", rounds=1), [1, 2, 2, 2])

    def test_number_still_on_its_own_person_is_kept(self):
        self.assertEqual(self.numbers("A"), [1, 2, 2, 2])


class GhostTests(unittest.TestCase):
    def shown(self, vis, frames, agree=False):
        """Kamera 1 ve 2'de iyi görünen 1 numara, kamera 1'de `frames` kare süren 5 numara (agree: kamera 2'de de)."""
        d, shown = lt.Delay(lambda g: g), []
        for f in range(1, 121):
            new = 20 <= f < 20 + frames
            rows = [(1, 10, 1., 1), (2, 11, 1., 1)] + [(c, 20, vis, 5) for c in ((1, 2) if agree else (1,)) if new]
            o = np.zeros((len(rows), len(ObsCol)))
            o[:, [ObsCol.CAM, ObsCol.LOCAL, ObsCol.VIS]] = [r[:3] for r in rows]
            pair = [(0, 1)] + ([(2, 3)] if new and agree else [])
            d.add(f, o, [r[3] for r in rows], np.array([a for a, _ in pair]), np.array([b for _, b in pair]),
                  np.ones(len(pair)), np.ones(len(pair)))
            shown += d.take(f)
        shown += d.take(0, end=True)
        self.assertTrue(all((g[:2] == 1).all() for _, g in shown))
        return {int(x) for _, g in shown for x in g[2:]}

    def test_short_hidden_number_seen_by_one_camera_is_not_drawn(self):
        self.assertEqual(self.shown(.2, 20), {0})

    def test_clear_or_confirmed_or_lasting_people_are_drawn_from_the_start(self):
        self.assertEqual(self.shown(.9, 20), {5})
        self.assertEqual(self.shown(.2, 20, agree=True), {5})
        self.assertEqual(self.shown(.2, 60), {5})

    def test_hidden_box_is_not_a_person_on_the_page(self):
        v = DirectView()
        v.update(1, [1, 5], {}, [False, False])
        v.fix(1, 0, [1, 0])
        self.assertEqual([v.lookup(i, 1, i, 0) for i in (0, 1, 2)], [(1, "direct"), (0, "hidden"), (0, "pending")])


class EdgeSliverTests(unittest.TestCase):
    def test_only_thin_boxes_on_the_side_edge_are_dropped(self):
        from cafe.core.tracking.common import edge_sliver
        self.assertTrue(edge_sliver([1900, 200, 1920, 600], 1920))
        self.assertFalse(edge_sliver([1000, 200, 1020, 600], 1920))
        self.assertFalse(edge_sliver([1800, 200, 1920, 600], 1920))


class RepairTests(unittest.TestCase):
    def delay(self, frames):
        """Kamera 1'de iz 10 ve 20; 5. karede karışıp numaraları ters kalmış."""
        d = lt.Delay(lambda g: g)
        o = np.zeros((2, len(ObsCol)))
        o[:, ObsCol.CAM], o[:, ObsCol.LOCAL] = 1, [10, 20]
        none = np.zeros(0, int)
        for f in range(1, frames + 1):
            d.add(f, o, [1, 2] if f < 5 else [2, 1], none, none, none, none)
        return d, o

    def test_mix_up_is_repaired_back_to_the_overlap(self):
        d, o = self.delay(9)
        d.repair(10, o, np.array([1, 2]), [(1, 2, 1, 6)])
        self.assertEqual([x[2].tolist() for x in d.frames], [[1, 2]] * 9)

    def test_person_hidden_at_the_moment_of_repair_is_repaired_too(self):
        d, o = self.delay(9)
        d.repair(12, o[:0], np.array([], int), [(1, 2, 1, 8)])
        self.assertEqual([x[2].tolist() for x in d.frames], [[1, 2]] * 9)

    def test_published_frames_are_left_alone(self):
        d, o = self.delay(9)
        d.done = 7
        d.repair(10, o, np.array([1, 2]), [(1, 2, 1, 6)])
        self.assertEqual([x[2].tolist() for x in d.frames][4:], [[2, 1]] * 3 + [[1, 2]] * 2)


class StaffLooksTests(unittest.TestCase):
    def setUp(self):
        self.staff, self.guest = np.eye(4)[0], np.eye(4)[1]
        self.looks = StaffLooks({"people": [{"name": "kasa", "samples": [{"1": self.staff.tolist()}]}], "threshold": .8})

    def run_frames(self, look_of, frames, alias=None):
        for f in frames:
            obs = [(f, 1, 10), (f, 1, 20)]
            self.looks.see(f, obs, {(1, 10): [(f, look_of(f))], (1, 20): [(f, self.guest)]})
            found = self.looks.number(f, [3, 4], alias or {})
        return found

    def test_registered_look_is_staff_and_guest_is_not(self):
        self.assertEqual(self.run_frames(lambda f: self.staff, range(1, 21)), {3})

    def test_one_time_likeness_does_not_make_staff(self):
        self.run_frames(lambda f: self.guest, range(1, 41))
        self.assertEqual(self.run_frames(lambda f: self.staff, range(41, 46)), set())

    def test_staff_follows_a_merged_number(self):
        self.assertEqual(self.run_frames(lambda f: self.staff, range(1, 21), {3: 2}), {2})

    def test_known_staff_stays_staff_without_counter_boxes(self):
        v = DirectView()
        v.known = {3}
        v.update(1, [3, 4], {}, [False, False])
        self.assertEqual(v.staff, {3})


if __name__ == "__main__":
    unittest.main()
