# File: files/animals/query/bigquery/Q1.sql
# -- Q1: How many pictures of zebras do we have in our database?
# -- Ground truth: select count(*) from ImageData where Species LIKE '%ZEBRA%';
# SELECT COUNT(*) AS count
# FROM animals_dataset.image_data_mm
# WHERE AI.IF(('Does this image contain a zebra?', image));
