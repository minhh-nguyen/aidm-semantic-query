# File: files/animals/query/bigquery/Q10.sql
#
# -- Q10: What is the city and station with most associated pictures showing zebras?
# -- Ground truth: select city, stationID from ImageData where Species LIKE
# '%ZEBRA%' group by city, stationID order by count(*) DESC limit 1;
# SELECT City AS city, StationID AS stationID
# FROM animals_dataset.image_data_mm
# WHERE AI.IF(('Does this image contain a zebra?', image))
# GROUP BY City, StationID
# ORDER BY COUNT(*) DESC
# LIMIT 1;
