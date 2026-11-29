# Santa 2026 Leaderboard History

Automated daily snapshots of the [Kaggle Santa 2026](https://www.kaggle.com/competitions/santa-2026) competition leaderboard, tracked for the **$10,000 Rudolph Prize**.

## Rudolph Prize Criterion
> "Awarded to the team holding 1st place on the leaderboard for the longest period of time between November 18, 2026 12:00 AM UTC and January 28, 2027 11:59 PM UTC."

## Dataset Structure
- `snapshots/`: Raw individual CSV leaderboard snapshots for each scheduled session.
- `leaderboard_history.parquet`: Compact, ultra-fast master table combining all historical snapshots.
- `leaderboard_history.csv`: Universal CSV mirror of all historical snapshots.
- `rudolph_prize_summary.csv`: Precomputed standings showing total hours and days held at Rank 1.

## Status as of 2026-11-29 00:00:42 UTC
- **Total Sessions Tracked**: 61
- **Current Rank 1 Leader**: `ghostmaxxx` (Score: `123,648`)
- **Last Submission**: `2026-11-28 16:33:21`
