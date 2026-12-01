"""Merge 71 image-grounded captions into the local Phase 2 scene inventory.
Usage: py -3.14 .\scripts\merge_phase2_keyframe_review.py
Place phase2_keyframe_review_71.csv in Phase 2/outputs first.
"""
import csv
from pathlib import Path

PHASE2 = Path(__file__).resolve().parents[1]
OUTPUTS = PHASE2 / 'outputs'
SOURCE = OUTPUTS / 'phase2_keyframe_review_71.csv'
INVENTORY = OUTPUTS / 'phase2_verified_scene_inventory.csv'
DESTINATION = OUTPUTS / 'phase2_keyframe_verified_inventory.csv'

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f'Missing required file: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))

def main():
    reviews = read_csv(SOURCE)
    inventory = read_csv(INVENTORY)
    review_by_id = {}
    for row in reviews:
        key = int(row['shot_id'])
        if key in review_by_id:
            raise ValueError(f'Duplicate review shot ID: {key}')
        review_by_id[key] = row
    inventory_ids = [int(r['shot_id']) for r in inventory]
    if len(inventory_ids) != len(set(inventory_ids)):
        raise ValueError('Inventory has duplicate shot IDs')
    if set(inventory_ids) != set(review_by_id):
        raise ValueError(f'ID mismatch: missing reviews {set(inventory_ids)-set(review_by_id)}; extra reviews {set(review_by_id)-set(inventory_ids)}')
    for row in inventory:
        review = review_by_id[int(row['shot_id'])]
        row['verified_caption'] = review['verified_caption']
        row['verification_status'] = review['verification_status']
        row['verification_source'] = review['verification_source']
        row['spoiler_sensitive'] = review['spoiler_sensitive']
        prior = row.get('review_notes', '').strip()
        new = review['review_notes'].strip()
        row['review_notes'] = ' | '.join(part for part in [prior, new] if part and part not in prior)
    fields = list(inventory[0].keys())
    if 'spoiler_sensitive' not in fields:
        fields.append('spoiler_sensitive')
    with DESTINATION.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(inventory)
    print(f'Merged {len(inventory)} shots into {DESTINATION}')
    print('Original inventory remains unchanged.')

if __name__ == '__main__':
    main()
