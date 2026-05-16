"""
Estimate total fan votes for each celebrity per season/week.

Uses task1_fan_share_final.csv (with model-based fan shares) 
and season_week_votes.csv to calculate individual vote counts.
"""

import pandas as pd
from pathlib import Path

def main():
    # Define paths
    base_dir = Path(__file__).parent.parent
    processed_dir = base_dir / "data" / "processed"
    
    # Load data
    fan_shares = pd.read_csv(processed_dir / "task1_fan_share_final.csv")
    season_week_votes = pd.read_csv(processed_dir / "season_week_votes.csv")
    
    print(f"Loaded task1_fan_share_final: {len(fan_shares)} rows")
    print(f"Loaded season_week_votes: {len(season_week_votes)} rows")
    
    # Merge the two datasets
    merged = fan_shares.merge(
        season_week_votes[['season', 'week', 'total_votes_millions']],
        on=['season', 'week'],
        how='left'
    )
    
    # Calculate individual votes (in millions)
    merged['votes_millions'] = merged['fan_share'] * merged['total_votes_millions']
    
    # Also calculate actual vote count (not in millions)
    merged['votes'] = merged['votes_millions'] * 1_000_000
    
    # Sort by season, week, and votes (descending)
    merged = merged.sort_values(
        ['season', 'week', 'votes_millions'], 
        ascending=[True, True, False]
    )
    
    # Select output columns
    output = merged[[
        'season', 'week', 'celebrity_name', 'fan_share', 
        'total_votes_millions', 'votes_millions', 'votes', 'model', 'voting_method'
    ]]
    
    # Save to CSV
    output_path = processed_dir / "estimated_fan_votes_final.csv"
    output.to_csv(output_path, index=False)
    print(f"\nSaved results to: {output_path}")
    
    # Display summary statistics
    print("\n" + "="*70)
    print("SUMMARY STATISTICS")
    print("="*70)
    
    # Show total votes by season
    season_summary = merged.groupby('season').agg({
        'votes_millions': 'sum',
        'celebrity_name': 'nunique'
    }).rename(columns={
        'votes_millions': 'total_votes_mil',
        'celebrity_name': 'unique_celebrities'
    })
    print("\nTotal Votes by Season (Top 10):")
    print(season_summary.head(10))
    
    # Show sample results
    print("\n" + "="*70)
    print("SAMPLE RESULTS (Season 1)")
    print("="*70)
    sample = output[output['season'] == 1].head(15)
    print(sample.to_string(index=False))
    
    # Show top 10 highest vote getters
    print("\n" + "="*70)
    print("TOP 10 HIGHEST INDIVIDUAL VOTE COUNTS (Single Week)")
    print("="*70)
    top10 = output.nlargest(10, 'votes_millions')[[
        'season', 'week', 'celebrity_name', 'votes_millions', 'model'
    ]]
    print(top10.to_string(index=False))

if __name__ == "__main__":
    main()
