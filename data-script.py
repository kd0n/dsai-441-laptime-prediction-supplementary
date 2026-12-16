#author: J Donahue
#project: dsai441 final: nascar lap prediction
#description:
#aggregates lap data per driver per race from nascar api. pulls weather
#data from open-meteo.com.
#cmd line input: trackid
#some common track ids: darlingtion - 4, bristol - 14, las vegas - 42
#full track list at https://cf.nascar.com/cacher/tracks.json
import sys
import csv
import requests
import pgeocode
import openmeteo_requests
import requests_cache
from retry_requests import retry
from timezonefinder import TimezoneFinder
from datetime import timedelta, date, datetime
import math
import numpy as np

def GetNGRaceInfo (trackid):
    ids = []
    for i in range(2,7):
        racelist = requests.get(f"https://cf.nascar.com/cacher/202{i}/race_list_basic.json").json()['series_1']
        for j in racelist:
            if (j['track_id'] == trackid):
                ids.append({
                    "race_id":j['race_id'], 
                    "race_season":j['race_season'], 
                    "race_date":j['race_date'], 
                    "actual_laps":j['actual_laps'], 
                    "total_race_time":j['total_race_time'], 
                    "pole_winner_speed":j['pole_winner_speed'],
                    "track_id":trackid
                })
    return ids

def GetWeather(raceDate, totalRaceTime, actualLaps, trackid):
    cache_session = requests_cache.CachedSession('.cache', expire_after = -1)
    retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
    openmeteo = openmeteo_requests.Client(session = retry_session)
    tzf =  TimezoneFinder()
    zipcode = ""
    tracks = requests.get(f"https://cf.nascar.com/cacher/tracks.json").json()['items']
    for i in tracks:
        if i['track_id'] == trackid:
            zipcode = i['zip'][:5]
            break
    nomi = pgeocode.Nominatim('us')
    a = nomi.query_postal_code(zipcode)
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude":a['latitude'], 
        "longitude":a['longitude'], 
        "start_date":raceDate[:10], 
        "end_date":(date(int(raceDate[:4]), int(raceDate[5:7]), int(raceDate[8:10])) + timedelta(days=1)),#change end date to next day
        "timezone":tzf.timezone_at(lng=a['longitude'], lat=a['latitude']),
        "hourly":["temperature_2m", "relative_humidity_2m", "cloud_cover"],
        "temperature_unit":"fahrenheit"
    }
    responses = openmeteo.weather_api(url, params = params)
    response = responses[0]
    hourly = response.Hourly()
    temp = hourly.Variables(0).ValuesAsNumpy()
    humidity = hourly.Variables(1).ValuesAsNumpy()
    cloud_cover = hourly.Variables(2).ValuesAsNumpy()
    startTime = (int(raceDate[11:13]) + int(raceDate[14:16])/60)
    startHour = math.floor(startTime)
    endTime = (startTime + int(totalRaceTime[:1]) + int(totalRaceTime[2:4])/60)
    endHour = math.floor(endTime)
    tom = np.arange(startTime, endTime, (endTime-startTime)/(actualLaps + 1))
    for i in range(len(tom)):
        if (tom[i] >= 24.):
            tom[i] = tom[i] - 24
    weather = []
    templine = []
    humline = []
    covline = []
    for i in range(startHour, endHour):
        templine.append((temp[i], temp[i] - temp[i + 1]))
        humline.append((humidity[i], humidity[i] - humidity[i + 1]))
        covline.append((temp[i], temp[i] - temp[i + 1]))
    processed = 0
    #set up first hour
    pf = (math.ceil(startTime) - startTime)/(endTime-startTime)
    if not (pf == 0):
        for x in np.arange(startTime-startHour, 1, (startTime-startHour)/(pf * actualLaps)):
            temp = x*templine[0][1] + templine[0][0]
            hum = x*humline[0][1] + humline[0][0]
            cov = x*covline[0][1] + covline[0][0]
            weather.append({
                "time":tom[processed],
                "temperature":temp,
                "humidity":hum,
                "cloud_cover":cov
            })
            processed += 1
    #loop middle hours
    if (len(templine) > 2):
        pmi = (((endTime-startTime)-((math.ceil(startTime) - startTime) + (endTime - math.floor(endTime))))/(endTime-startTime))/(len(templine)-2)
        for i in range(1, len(templine) - 1):
            for x in np.arange(0, 1, 1/(pmi * actualLaps)):
                temp = x*templine[i][1] + templine[i][0]
                hum = x*humline[i][1] + humline[i][0]
                cov = x*covline[i][1] + covline[i][0]
                weather.append({
                    "time":tom[processed],
                    "temperature":temp,
                    "humidity":hum,
                    "cloud_cover":cov
                })
                processed += 1
    #set up last hour
    if (len(templine) > 1):
        last = len(templine)-1
        for x in np.arange(0, endTime - math.floor(endTime), (endTime - math.floor(endTime))/(actualLaps*(1 - (processed / actualLaps)))):
            temp = x*templine[last][1] + templine[last][0]
            hum = x*humline[last][1] + humline[last][0]
            cov = x*covline[last][1] + covline[last][0]
            weather.append({
                "time":tom[processed],
                "temperature":temp,
                "humidity":hum,
                "cloud_cover":cov
            })
            processed += 1
    return weather

def tryfloat(input):
    try:
        float(input)
    except:
        return False
    return True

def GetRaceLaps(raceinfo):
    cars = requests.get(f"https://cf.nascar.com/cacher/{raceinfo['race_season']}/1/{raceinfo['race_id']}/lap-times.json").json()['laps']
    all_stops = requests.get(f"https://cf.nascar.com/cacher/live/series_1/{raceinfo['race_id']}/live-pit-data.json").json()
    laps = []
    for car in cars:
        number = car['Number']#car number, informational not a predictor
        car_stops = []
        stop_laps = []
        for stop in all_stops:
            if (int(stop['vehicle_number']) == int(number)):
                car_stops.append(stop)
                stop_laps.append(stop['lap_count'])
        run = 0 #green flag runs, informational not a predictor
        #predictors
        run_laps = 0 #green laps since last caution
        last_lap  = -1
        run_median_lap = []
        rf_laps = 0 #exclude caution laps
        rr_laps = 0
        lf_laps = 0
        lr_laps = 0
        weather = GetWeather(raceinfo['race_date'], raceinfo['total_race_time'], raceinfo['actual_laps'], raceinfo['track_id'])
        #end predictors
        consec_out = 0
        run_reset = False
        for lap in car['Laps']:
            if (lap['Lap'] in stop_laps):#lap = pit lap
                stop = None
                for i in car_stops:
                    if (i['lap_count'] == lap['Lap']):
                        stop = i
                if (stop['left_front_tire_changed']):
                    lf_laps = 0
                if (stop['left_rear_tire_changed']):
                    lr_laps = 0
                if (stop['right_front_tire_changed']):
                    rf_laps = 0
                if (stop['right_rear_tire_changed']):
                    rr_laps = 0
                run_reset = True
                run += 1
                run_median_lap = []
                last_lap = -1
                run_laps = 0
            elif(lap['LapTime'] == None or not tryfloat(lap['LapSpeed']) or float(lap['LapSpeed']) < raceinfo['pole_winner_speed'] * 0.8):
                consec_out += 1
                last_lap = -1
                if (consec_out >= 3):
                    if not (run_reset):
                        run_reset = True
                        run += 1
                        run_median_lap = []
                        run_laps = 0
            else:
                consec_out = 0
                run_reset = False
                if (last_lap == -1 or len(run_median_lap) == 0):
                    run_median_lap.append(lap['LapTime'])
                    last_lap = lap['LapTime']
                    run_laps += 1
                    rf_laps += 1
                    rr_laps += 1
                    lf_laps += 1
                    lr_laps += 1
                else:
                    run_median_lap.append(lap['LapTime'])
                    line = {
                        'raceid':raceinfo['race_id'],
                        'car':number, 
                        'lap_time':lap['LapTime'], 
                        'lap':lap['Lap'], 
                        'run':run, 
                        'run_laps':run_laps, 
                        'last_lap':last_lap, 
                        'run_median':np.median(run_median_lap), 
                        'position':lap['RunningPos'], 
                        'rf_laps':rf_laps, 
                        'rr_laps':rr_laps, 
                        'lf_laps':lf_laps, 
                        'lr_laps':lr_laps,
                        "time":weather[lap['Lap'] - 1]['time'],
                        'temperature':weather[lap['Lap'] - 1]['temperature'],
                        'humidity':weather[lap['Lap'] - 1]['humidity'],
                        'cloud_cover':weather[lap['Lap'] - 1]['cloud_cover']
                    }
                    laps.append(line)
                    run_laps += 1
                    rf_laps += 1
                    rr_laps += 1
                    lf_laps += 1
                    lr_laps += 1
                    last_lap = lap['LapTime']
    return laps

#main loop--------------------------------------------------------
full_laps = []
for i in (GetNGRaceInfo(int(sys.argv[1]))):
    full_laps += GetRaceLaps(i)

filename = f"ngraces{sys.argv[1]}.csv"
fieldnames = ['raceid', 'car', 'run', 'lap_time', 'lap', 'run_laps', 'last_lap', 'run_median', 'position', 'rf_laps', 'rr_laps', 'lf_laps', 'lr_laps', 'time', 'temperature', 'humidity', 'cloud_cover']
with open(filename, mode='w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(full_laps)