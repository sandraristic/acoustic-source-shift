import pandas as pd,numpy as np,re
def load():
    m=pd.read_csv(''+__import__('os').environ.get('DATA_ROOT','data')+'/gunshot-audio-all-metadata.csv');m.columns=[c.strip() for c in m.columns]
    m['locs']=m.gunshot_location_in_seconds.apply(lambda s:[float(x) for x in re.findall(r'[-+]?\d*\.?\d+(?:e[-+]?\d+)?',str(s))])
    return m
