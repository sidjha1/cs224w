from solar_hc.corpus.snapshots import schedule


def test_schedule_is_seeded_coincident_seasonal_and_original_time_aligned():
    config = {'seed': 224, 'season_days': [45, 135, 225, 315],
              'hours': [9., 12., 15.], 'snapshot_alternatives': 3}
    slots = schedule(config, 'physical_feeder_a')
    assert slots == schedule(config, 'physical_feeder_a')
    assert slots != schedule(config, 'physical_feeder_b')
    assert len(slots) == 12
    for slot in slots:
        assert len(set(slot['indices'])) == 3
        for index in slot['indices']:
            assert 0 <= index < 35040
            assert ((index + 1) * .25) % 24 == slot['hour']
            assert abs(index // 96 + 1 - config['season_days'][slot['season'] - 1]) <= 20
    # The same sampled day is used at each of the three hours of a season.
    for season in range(4):
        group = slots[season * 3:season * 3 + 3]
        assert len({tuple(i // 96 for i in item['indices']) for item in group}) == 1
