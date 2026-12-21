# Match airlines to images of their logos.
# File: files/mmqa/query/bigquery/q7.sql
#
# SELECT t.Airlines, i.uri
# FROM mmqa.tampa_international_airport t, mmqa.images i
# WHERE AI.IF(
#   STRUCT(
#       "You will be provided with an airline name and an image. ",
#       "Determine if the image shows the logo of the airline. ",
#       "Airline: ", t.Airlines, ", Image: ", i.uri
#   )
# );
