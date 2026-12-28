import pandas as pd
import numpy as np

def _sem_agg_join(left_join_column, left_df, right_join_column, right_df):
    # Aggregation dictionary using named aggregations to avoid lambda naming issues
    # Generate exactly 8 features as required:
    # 1. Mean: typical demand at this hour-of-week (central tendency)
    # 2. Std: variability — helps model understand uncertainty
    # 3. Min/Max: range of typical demand — useful for outlier detection and range understanding
    # 4. Median: robust central tendency (less sensitive to outliers than mean)
    # 5. 10th percentile: lower typical bound — captures low-demand scenarios
    # 6. 90th percentile: upper typical bound — captures high-demand scenarios
    # 7. Count: reliability indicator (how many historical observations support this aggregate)
    # 8. Range (max - min): spread of typical demand — adds contextual scale information
    
    agg_dict = {
        'mean_verbrauch': pd.NamedAgg(column='verbrauch_messung', aggfunc='mean'),
        'std_verbrauch': pd.NamedAgg(column='verbrauch_messung', aggfunc='std'),
        'min_verbrauch': pd.NamedAgg(column='verbrauch_messung', aggfunc='min'),
        'max_verbrauch': pd.NamedAgg(column='verbrauch_messung', aggfunc='max'),
        'median_verbrauch': pd.NamedAgg(column='verbrauch_messung', aggfunc='median'),
        'p10_verbrauch': pd.NamedAgg(column='verbrauch_messung', aggfunc=lambda x: x.quantile(0.1)),
        'p90_verbrauch': pd.NamedAgg(column='verbrauch_messung', aggfunc=lambda x: x.quantile(0.9)),
        'range_verbrauch': pd.NamedAgg(column='verbrauch_messung', aggfunc=lambda x: x.max() - x.min())
    }
    
    # Aggregate right_df by the join column
    right_agg = right_df.groupby(right_join_column).agg(**agg_dict)
    
    # Rename columns to meaningful names
    right_agg = right_agg.rename(columns={
        'mean_verbrauch': 'verbrauch_messung_mean_wochenstunde',
        'std_verbrauch': 'verbrauch_messung_std_wochenstunde',
        'min_verbrauch': 'verbrauch_messung_min_wochenstunde',
        'max_verbrauch': 'verbrauch_messung_max_wochenstunde',
        'median_verbrauch': 'verbrauch_messung_median_wochenstunde',
        'p10_verbrauch': 'verbrauch_messung_p10_wochenstunde',
        'p90_verbrauch': 'verbrauch_messung_p90_wochenstunde',
        'range_verbrauch': 'verbrauch_messung_range_wochenstunde'
    })
    
    # Perform left join
    left_df_joined = left_df.merge(
        right_agg.reset_index(),
        how='left',
        left_on=left_join_column,
        right_on=right_join_column
    )
    
    # Drop the right join column (redundant)
    left_df_joined = left_df_joined.drop(columns=[right_join_column])
    
    # Return the full dataframe with original columns plus new features
    # This satisfies the requirement that original columns are retained
    return left_df_joined