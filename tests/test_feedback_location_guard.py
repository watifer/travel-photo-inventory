"""Revision feedback must not be rejected for ordinary Polish durations, counts or directions."""

import unittest

from photo_inventory.project_scan import _contains_private_location_data


class FeedbackLocationGuardTests(unittest.TestCase):
    def test_ordinary_revision_text_is_accepted(self):
        for text in (
            "Skróć scenę 3 do 8,3 s i popraw podpis.",
            "Scena 16: klip 15,7 s, dodaj komentarz",
            "Zmień podpis w scenie 2, 4 i 5.",
            "Dodaj dwa komentarze do wideo w scenie 5 po 1,8 s i 9,5 s",
            "Scena 7 od 12 s do 20 s, potem 3 w lewo",
            "Usuń scenę 4 z 6 w Omanie, daj krótszy opis",
        ):
            with self.subTest(text=text):
                self.assertFalse(_contains_private_location_data(text))

    def test_real_coordinates_and_paths_are_still_rejected(self):
        for text in (
            "Oman, Salalah 17.0194, 54.0897 zachowaj",
            "52,2297, 21,0122",
            "N 23.12 E 56.65",
            "12.5 N, 45.6 E",
            "C:\\Users\\jan\\zdjecia",
            "/home/user/zdjecia/oman",
        ):
            with self.subTest(text=text):
                self.assertTrue(_contains_private_location_data(text))

    def test_web_links_are_not_paths(self):
        self.assertFalse(_contains_private_location_data("https://example.com/a"))


if __name__ == "__main__":
    unittest.main()
