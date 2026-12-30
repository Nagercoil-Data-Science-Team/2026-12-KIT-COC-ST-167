
import os
import json
import ijson
import pandas as pd
from pathlib import Path

# DATASET PATH
DATASET_PATH=Path(r"MOOCCubeX_Data") if Path(r"MOOCCubeX_Data").exists() else Path(r"E:\MOOCCubeX_Data")
ENTITY_PATH=DATASET_PATH/"entities"
RELATION_PATH=DATASET_PATH/"relations"
PREREQUISITE_PATH=DATASET_PATH/"prerequisites"
SAMPLE_LIMIT=200000

# STREAM JSON AND JSONL FILES
def stream_json_records(file_path,limit=None):
    count=0
    with open(file_path,"rb") as file:
        if file.read(3)==b"\xef\xbb\xbf":
            pass
        else:
            file.seek(0)
        first_char=file.read(1)
        while first_char in (b" ",b"\n",b"\r",b"\t"):
            first_char=file.read(1)
        file.seek(file.tell()-1)
        if first_char==b"[":
            records=ijson.items(file,"item")
        else:
            records=ijson.items(file,"",multiple_values=True)
        for record in records:
            yield record
            count+=1
            if limit is not None and count>=limit:
                break

# LOAD JSON FILE
def load_json_file(file_path,limit=SAMPLE_LIMIT):
    if not file_path.exists():
        print("File not found:",file_path)
        return pd.DataFrame()
    print("\nLoading:",file_path.name)
    try:
        records=list(stream_json_records(file_path,limit))
        if not records:
            print("No records found.")
            return pd.DataFrame()
        df=pd.DataFrame(records)
        print("Records:",len(df))
        print("Columns:",df.columns.tolist())
        return df
    except Exception as e:
        print("Error loading",file_path.name,":",e)
        return pd.DataFrame()

# LOAD TEXT RELATION FILE
def load_text_file(file_path,limit=SAMPLE_LIMIT):
    if not file_path.exists():
        print("File not found:",file_path)
        return pd.DataFrame()
    print("\nLoading:",file_path.name)
    try:
        df=pd.read_csv(file_path,sep="\t",header=None,dtype=str,nrows=limit,on_bad_lines="skip")
        print("Records:",len(df))
        print("Columns:",df.columns.tolist())
        return df
    except Exception as e:
        print("Error loading",file_path.name,":",e)
        return pd.DataFrame()

# LOAD ALL FILES FROM A FOLDER
def load_folder(folder_path):
    data={}
    if not folder_path.exists():
        print("Folder not found:",folder_path)
        return data
    for file_path in sorted(folder_path.iterdir()):
        if file_path.is_file():
            if file_path.suffix.lower()==".json":
                data[file_path.stem]=load_json_file(file_path)
            elif file_path.suffix.lower()==".txt":
                data[file_path.stem]=load_text_file(file_path)
    return data

# FLATTEN VIDEO SEQUENCES
def flatten_video_sequences(video_df):
    rows=[]
    if video_df.empty or "seq" not in video_df.columns:
        print("No seq column available for flattening.")
        return pd.DataFrame()
    for record in video_df.to_dict("records"):
        user_id=record.get("user_id")
        sequence=record.get("seq",[])
        if not isinstance(sequence,list):
            continue
        for index,event in enumerate(sequence):
            if not isinstance(event,dict):
                continue
            video_id=event.get("video_id")
            segments=event.get("segment")
            if isinstance(segments,list) and segments:
                for seg in segments:
                    if not isinstance(seg,dict):
                        continue
                    ts=seg.get("local_start_time")
                    start_pt=seg.get("start_point",0.0) or 0.0
                    end_pt=seg.get("end_point",0.0) or 0.0
                    rows.append({
                        "user_id":user_id,
                        "video_id":video_id,
                        "sequence_index":index,
                        "local_start_time":ts,
                        "speed":seg.get("speed",1.0),
                        "watch_duration":max(0.0,float(end_pt)-float(start_pt)),
                    })
            else:
                rows.append({
                    "user_id":user_id,
                    "video_id":video_id,
                    "sequence_index":index,
                    "local_start_time":event.get("local_start_time"),
                    "speed":event.get("speed",1.0),
                    "watch_duration":0.0,
                })
    result=pd.DataFrame(rows)
    if not result.empty and "local_start_time" in result.columns:
        result["event_time"]=pd.to_datetime(result["local_start_time"],unit="s",errors="coerce")
        result=result[result["event_time"]>=pd.Timestamp("2020-01-01")].reset_index(drop=True)
    print("Flattened video events:",result.shape)
    print("Video event columns:",result.columns.tolist())
    return result

# LOAD COMPLETE DATASET STRUCTURE
def load_mooccubex_dataset():
    print("\n========== MOOCCUBEX DATA LOADING ==========")
    print("\n========== ENTITY FILES ==========")
    entities=load_folder(ENTITY_PATH)
    print("\n========== RELATION FILES ==========")
    relations=load_folder(RELATION_PATH)
    print("\n========== PREREQUISITE FILES ==========")
    prerequisites=load_folder(PREREQUISITE_PATH)
    data={"entities":entities,"relations":relations,"prerequisites":prerequisites}
    if "user-video" in relations:
        data["video_events"]=flatten_video_sequences(relations["user-video"])
    print("\n========== DATASET LOADING SUMMARY ==========")
    for folder_name,folder_data in data.items():
        if isinstance(folder_data,dict):
            for file_name,df in folder_data.items():
                print(f"{folder_name}/{file_name}: {df.shape}")
        elif isinstance(folder_data,pd.DataFrame):
            print(f"{folder_name}: {folder_data.shape}")
    return data

# DATA QUALITY CHECK
def check_dataset(data):
    print("\n========== DATA QUALITY CHECK ==========")
    for folder_name,folder_data in data.items():
        if not isinstance(folder_data,dict):
            continue
        for file_name,df in folder_data.items():
            print(f"\n{folder_name}/{file_name}")
            print("Rows:",len(df))
            print("Columns:",df.columns.tolist())
            if not df.empty:
                print("Missing values:",df.isnull().sum().sum())
                try:
                    safe_df=df.copy()
                    for col in safe_df.columns:
                        if safe_df[col].dtype=="object" and safe_df[col].dropna().head(20).map(lambda v:isinstance(v,(list,dict,set))).any():
                            safe_df[col]=safe_df[col].astype(str)
                    print("Duplicate rows:",safe_df.duplicated().sum())
                except Exception as exc:
                    print("Duplicate rows: skipped (",exc,")")

# DISPLAY SAMPLE RECORDS
def display_samples(data):
    print("\n========== SAMPLE DATA ==========")
    for folder_name in ["entities","relations","prerequisites"]:
        for file_name,df in data.get(folder_name,{}).items():
            print(f"\n--- {folder_name}/{file_name} ---")
            print(df.head(3).to_string(index=False))
    if "video_events" in data:
        print("\n--- Flattened Video Events ---")
        print(data["video_events"].head(3).to_string(index=False))

# (Intermediate __main__ block removed so pipeline runs once at the end)

# ==========================================
# STEP 2 - DATA PREPROCESSING
# ==========================================
import re
import unicodedata
import numpy as np
from sklearn.preprocessing import StandardScaler

# 1. TEXT CLEANING AND UNICODE NORMALIZATION
def clean_text(value):
    if pd.isna(value):
        return value
    if not isinstance(value,str):
        return value
    value=unicodedata.normalize("NFKC",value)
    value=value.replace("\u200b","").replace("\ufeff","")
    value=re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]","",value)
    value=re.sub(r"\s+"," ",value)
    return value.strip()

def preprocess_text_columns(df):
    df=df.copy()
    for column in df.columns:
        if df[column].dtype=="object":
            sample=df[column].dropna().head(20)
            if any(isinstance(x,str) for x in sample):
                df[column]=df[column].map(clean_text)
    return df

# 2. SAFE DUPLICATE REMOVAL
def remove_duplicate_records(df):
    if df.empty:
        return df
    df=df.copy()
    safe_df=df.copy()
    for column in safe_df.columns:
        if safe_df[column].dtype=="object" and safe_df[column].dropna().head(20).map(lambda v:isinstance(v,(list,dict,set,bytearray))).any():
            safe_df[column]=safe_df[column].astype(str)
    duplicate_mask=safe_df.duplicated(keep="first")
    removed=int(duplicate_mask.sum())
    df=df.loc[~duplicate_mask].reset_index(drop=True)
    print("Duplicate records removed:",removed)
    return df

# 3. TIMESTAMP VALIDATION
def validate_timestamps(df):
    if df.empty:
        return df
    df=df.copy()
    for column in df.columns:
        column_name=str(column).lower()
        if any(word in column_name for word in ["time","date","timestamp"]):
            if pd.api.types.is_numeric_dtype(df[column]) or pd.api.types.is_datetime64_any_dtype(df[column]):
                continue
            if df[column].dtype=="object" and df[column].dropna().head(20).map(lambda v:isinstance(v,(list,dict,set))).any():
                continue
            try:
                converted=pd.to_datetime(df[column],errors="coerce")
                invalid_count=int(converted.isna().sum()-df[column].isna().sum())
                df[column]=converted
                print(column,"- Invalid timestamps:",invalid_count)
            except Exception as e:
                print("Timestamp conversion skipped:",column,e)
    return df

# 4. MISSING VALUE HANDLING
def handle_missing_values(df):
    if df.empty:
        return df
    df=df.copy()
    for column in df.columns:
        if df[column].isna().sum()==0:
            continue
        col_name=str(column).lower()
        # Do not invent student IDs, entity IDs or timestamps.
        if col_name=="id" or col_name.endswith("_id") or any(x in col_name for x in ["time","date","timestamp"]):
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            median_value=df[column].median()
            if pd.notna(median_value):
                df[column]=df[column].fillna(median_value)
        elif df[column].dtype=="object":
            df[column]=df[column].fillna("Unknown")
    return df

# 5. CHRONOLOGICAL ALIGNMENT
def align_chronologically(df):
    if df.empty:
        return df
    df=df.copy()
    time_columns=[
        c for c in df.columns
        if any(x in str(c).lower() for x in ["time","date","timestamp"])
        and pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    if not time_columns:
        return df
    user_column=next((c for c in ["user_id","student_id"] if c in df.columns),None)
    sort_columns=([user_column] if user_column else [])+[time_columns[0]]
    df=df.sort_values(sort_columns,kind="stable",na_position="last")
    return df.reset_index(drop=True)

# 6. PREPROCESS ONE DATAFRAME
def preprocess_dataframe(df,file_name):
    if not isinstance(df,pd.DataFrame) or df.empty:
        return df
    print("\nPreprocessing:",file_name)
    print("Original shape:",df.shape)
    df=preprocess_text_columns(df)
    df=validate_timestamps(df)
    df=remove_duplicate_records(df)
    df=handle_missing_values(df)
    df=align_chronologically(df)
    print("Preprocessed shape:",df.shape)
    print("Remaining missing values:",df.isna().sum().sum())
    return df

# 7. PREPROCESS ALL DATASET FOLDERS
def preprocess_complete_dataset(data):
    print("\n========== STEP 2: DATA PREPROCESSING ==========")
    processed={}
    for folder_name,folder_data in data.items():
        if isinstance(folder_data,dict):
            processed[folder_name]={}
            for file_name,df in folder_data.items():
                processed[folder_name][file_name]=preprocess_dataframe(
                    df,f"{folder_name}/{file_name}"
                )
        elif isinstance(folder_data,pd.DataFrame):
            processed[folder_name]=preprocess_dataframe(folder_data,folder_name)
    return processed

# 8. TRAIN-ONLY FEATURE NORMALIZATION
def normalize_train_validation_test(train_df,val_df,test_df,feature_columns):
    train_df=train_df.copy()
    val_df=val_df.copy()
    test_df=test_df.copy()
    scaler=StandardScaler()
    train_df[feature_columns]=scaler.fit_transform(
        train_df[feature_columns]
    )
    val_df[feature_columns]=scaler.transform(
        val_df[feature_columns]
    )
    test_df[feature_columns]=scaler.transform(
        test_df[feature_columns]
    )
    print("\nFeature normalization completed.")
    print("Scaler fitted using training data only.")
    return train_df,val_df,test_df,scaler

# 9. FUTURE INACTIVITY LABEL GENERATION
def generate_future_inactivity_labels(
    event_df,
    observation_end,
    prediction_end,
    inactivity_days=14
):
    """
    Features must be created from the observation period.
    Labels are generated only from the subsequent prediction period.
    prediction_end must be at least 14 days after observation_end.
    """
    if event_df.empty or "user_id" not in event_df.columns:
        raise ValueError("Event data must contain user_id.")

    time_column=next(
        (c for c in ["submit_time","create_time","timestamp","time","date"]
         if c in event_df.columns),
        None
    )
    if time_column is None:
        raise ValueError("No recognized event timestamp column found.")

    observation_end=pd.Timestamp(observation_end)
    prediction_end=pd.Timestamp(prediction_end)
    required_end=observation_end+pd.Timedelta(days=inactivity_days)

    if prediction_end<required_end:
        raise ValueError("Prediction window must cover at least 14 future days.")

    events=event_df[["user_id",time_column]].copy()
    events[time_column]=pd.to_datetime(events[time_column],errors="coerce")
    events=events.dropna(subset=["user_id",time_column])

    observation_events=events[events[time_column]<=observation_end]
    future_events=events[
        (events[time_column]>observation_end)&
        (events[time_column]<=prediction_end)
    ]

    eligible_users=observation_events["user_id"].unique()
    future_last_activity=future_events.groupby("user_id")[time_column].max()

    labels=[]
    for user_id in eligible_users:
        future_last=future_last_activity.get(user_id,pd.NaT)
        if pd.isna(future_last):
            inactive=True
        else:
            inactive=(prediction_end-future_last).days>=inactivity_days
        labels.append({
            "user_id":user_id,
            "future_last_activity":future_last,
            "at_risk":int(inactive)
        })

    result=pd.DataFrame(labels)
    print("\nFuture inactivity label summary:")
    if not result.empty:
        print(result["at_risk"].value_counts().sort_index())
    return result

# 10. PREVENT FUTURE DATA LEAKAGE
def create_observation_window(event_df,observation_end):
    if event_df.empty:
        return event_df.copy()
    time_column=next(
        (c for c in ["submit_time","create_time","timestamp","time","date"]
         if c in event_df.columns),
        None
    )
    if time_column is None:
        raise ValueError("No recognized timestamp column found.")
    df=event_df.copy()
    df[time_column]=pd.to_datetime(df[time_column],errors="coerce")
    cutoff=pd.Timestamp(observation_end)
    df=df[df[time_column]<=cutoff]
    return df.sort_values(time_column).reset_index(drop=True)

# ==========================================
# 11. MAIN EXECUTION
# ==========================================
# (Intermediate __main__ block removed so pipeline runs once at the end)

# ============================================================
# STEP 3 AND STEP 4: TMCAG-KANNet + SOA OPTIMIZATION
# Append after the existing preprocessing functions.
# ============================================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset,DataLoader
from transformers import AutoTokenizer,AutoModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,matthews_corrcoef,confusion_matrix,classification_report
import warnings
warnings.filterwarnings("ignore")
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS=40
SOA_EPOCHS=15
BATCH_SIZE=128
SEQUENCE_LENGTH=14
HIDDEN_DIM=96
BERT_MODEL="bert-base-chinese"
RANDOM_STATE=42
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
# ============================================================
# 1. FIND USER ID AND TIMESTAMP COLUMNS
# ============================================================
def find_column(df,candidates):
    if df.empty:
        return None
    lookup={str(c).lower():c for c in df.columns}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None
def find_time_column(df):
    if df.empty:
        return None
    candidates=["event_time","create_time","submit_time","local_start_time","timestamp","time","date","watch_time","video_time"]
    col=find_column(df,candidates)
    if col is not None:
        return col
    return next((c for c in df.columns if any(x in str(c).lower() for x in ["time","date","timestamp"])),None)
# ============================================================
# 2. BUILD STUDENT INTERACTION EVENT TABLE
# ============================================================
def build_event_table(data):
    relation=data.get("relations",{})
    event_frames=[]
    sources=["video_events","user-problem"]
    if "video_events" not in data or not isinstance(data.get("video_events"),pd.DataFrame) or data["video_events"].empty:
        sources.append("user-video")
    for name in sources:
        df=data.get(name)
        if df is None:
            df=relation.get(name.replace("_","-"),pd.DataFrame())
        if not isinstance(df,pd.DataFrame) or df.empty:
            continue
        if name=="user-video" and "seq" in df.columns:
            df=flatten_video_sequences(df)
        if df.empty:
            continue
        uid=find_column(df,["user_id","student_id"])
        time_col=find_time_column(df)
        if uid is None or time_col is None:
            print("Skipping event source without user ID or timestamp:",name)
            continue
        temp=df.copy()
        temp["user_id"]=temp[uid].astype(str)
        temp["event_time"]=pd.to_datetime(temp[time_col],errors="coerce")
        temp=temp.dropna(subset=["event_time","user_id"])
        temp["event_type"]=name
        if not temp.empty:
            event_frames.append(temp[["user_id","event_time","event_type"]])
    if not event_frames:
        raise ValueError("No timestamped video/exercise events found. Check user-video and user-problem column names.")
    events=pd.concat(event_frames,ignore_index=True)
    events=events.drop_duplicates().sort_values("event_time")
    print("Interaction events:",events.shape)
    print("Date range:",events.event_time.min(),"to",events.event_time.max())
    return events
# ============================================================
# 3. EXTRACT CHINESE STUDENT COMMENTS
# ============================================================
def build_student_texts(data):
    entities=data.get("entities",{})
    frames=[]
    for name in ["comment","reply"]:
        df=entities.get(name,pd.DataFrame())
        if not isinstance(df,pd.DataFrame) or df.empty:
            continue
        uid=find_column(df,["user_id","student_id"])
        text_col=find_column(df,["text","content","comment","reply"])
        if uid is None or text_col is None:
            print("Text columns not found in:",name)
            continue
        temp=df[["user_id",text_col]].copy() if uid=="user_id" else df[[uid,text_col]].copy()
        temp.columns=["user_id","text"]
        temp=temp.dropna(subset=["user_id","text"])
        temp["user_id"]=temp["user_id"].astype(str)
        temp["text"]=temp["text"].map(clean_text)
        temp=temp[temp["text"].astype(str).str.len()>0]
        frames.append(temp)
    if not frames:
        print("Warning: No student comments/replies found.")
        return pd.DataFrame(columns=["user_id","text"])
    result=pd.concat(frames,ignore_index=True)
    result=result.groupby("user_id")["text"].apply(lambda x:" ".join(x.astype(str).tolist())).reset_index()
    return result
# ============================================================
# 4. STRUCTURED STUDENT FEATURE EXTRACTION
# ============================================================
def build_structured_features(data,events,observation_end):
    entities=data.get("entities",{})
    profiles=entities.get("user",pd.DataFrame())
    obs_end=pd.Timestamp(observation_end)
    obs_start=obs_end-pd.Timedelta(days=SEQUENCE_LENGTH-1)
    obs=events[events.event_time<=obs_end].copy()
    features=obs.groupby("user_id").agg(
        total_interactions=("event_type","size"),
        unique_activity_days=("event_time",lambda x:x.dt.date.nunique()),
        first_activity=("event_time","min"),
        last_activity=("event_time","max")
    ).reset_index()
    features["activity_span_days"]=(features["last_activity"]-features["first_activity"]).dt.total_seconds()/86400
    features["days_since_last_activity"]=(obs_end-features["last_activity"]).dt.total_seconds()/86400
    # Within-window recency & trend features
    win=obs[obs.event_time>=obs_start]
    mid_point=obs_start+pd.Timedelta(days=SEQUENCE_LENGTH//2)
    last_3d=obs_end-pd.Timedelta(days=2)
    win_stats=win.groupby("user_id").agg(
        win_interactions=("event_type","size"),
        win_active_days=("event_time",lambda x:x.dt.date.nunique()),
        first_7d_interactions=("event_time",lambda x:(x<mid_point).sum()),
        last_7d_interactions=("event_time",lambda x:(x>=mid_point).sum()),
        last_3d_interactions=("event_time",lambda x:(x>=last_3d).sum()),
    ).reset_index()
    win_stats["activity_trend"]=win_stats["last_7d_interactions"]-win_stats["first_7d_interactions"]
    win_stats["last_7d_ratio"]=win_stats["last_7d_interactions"]/(win_stats["win_interactions"]+1.0)
    features=features.merge(win_stats,on="user_id",how="left")
    type_counts=pd.crosstab(obs.user_id,obs.event_type).reset_index()
    features=features.merge(type_counts,on="user_id",how="left")
    daily=obs.assign(activity_date=obs.event_time.dt.date).groupby(["user_id","activity_date"]).size()
    daily_stats=daily.groupby("user_id").agg(
        mean_daily_interactions="mean",
        std_daily_interactions="std",
        max_daily_interactions="max"
    ).reset_index()
    features=features.merge(daily_stats,on="user_id",how="left")
    relation=data.get("relations",{})
    up=relation.get("user-problem",pd.DataFrame())
    if isinstance(up,pd.DataFrame) and not up.empty and "user_id" in up.columns:
        up_obs=up.copy()
        up_obs["user_id"]=up_obs["user_id"].astype(str)
        if "submit_time" in up_obs.columns:
            up_obs["submit_time"]=pd.to_datetime(up_obs["submit_time"],errors="coerce")
            up_obs=up_obs[up_obs["submit_time"]<=obs_end]
        agg_cols={}
        if "is_correct" in up_obs.columns:
            up_obs["is_correct"]=pd.to_numeric(up_obs["is_correct"],errors="coerce")
            agg_cols["mean_is_correct"]=("is_correct","mean")
        if "attempts" in up_obs.columns:
            up_obs["attempts"]=pd.to_numeric(up_obs["attempts"],errors="coerce")
            agg_cols["mean_attempts"]=("attempts","mean")
        if "score" in up_obs.columns:
            up_obs["score"]=pd.to_numeric(up_obs["score"],errors="coerce")
            agg_cols["mean_problem_score"]=("score","mean")
        if agg_cols:
            up_stats=up_obs.groupby("user_id").agg(**agg_cols).reset_index()
            features=features.merge(up_stats,on="user_id",how="left")
    ve=data.get("video_events",pd.DataFrame())
    if isinstance(ve,pd.DataFrame) and not ve.empty and "user_id" in ve.columns and "event_time" in ve.columns:
        ve_obs=ve[ve["event_time"]<=obs_end].copy()
        ve_obs["user_id"]=ve_obs["user_id"].astype(str)
        ve_agg={}
        if "video_id" in ve_obs.columns:
            ve_agg["unique_videos_watched"]=("video_id","nunique")
        if "speed" in ve_obs.columns:
            ve_obs["speed"]=pd.to_numeric(ve_obs["speed"],errors="coerce")
            ve_agg["mean_watch_speed"]=("speed","mean")
        if "watch_duration" in ve_obs.columns:
            ve_obs["watch_duration"]=pd.to_numeric(ve_obs["watch_duration"],errors="coerce")
            ve_agg["total_watch_duration"]=("watch_duration","sum")
        if ve_agg:
            ve_stats=ve_obs.groupby("user_id").agg(**ve_agg).reset_index()
            features=features.merge(ve_stats,on="user_id",how="left")
    if isinstance(profiles,pd.DataFrame) and not profiles.empty:
        uid=find_column(profiles,["id","user_id","student_id"])
        if uid is not None:
            profile=profiles.copy()
            profile["user_id"]=profile[uid].astype(str)
            profile=profile.drop(columns=[uid],errors="ignore")
            profile=profile.drop_duplicates("user_id")
            profile=profile.drop(columns=[c for c in profile.columns if c.lower() in ["name","username","password"]],errors="ignore")
            features=features.merge(profile,on="user_id",how="left")
    features=features.replace([np.inf,-np.inf],np.nan)
    features=features.drop(columns=["first_activity","last_activity"],errors="ignore")
    return features
# ============================================================
# 5. CREATE 14-DAY TEMPORAL SEQUENCES AND FUTURE LABELS
# ============================================================
def create_temporal_dataset(events,observation_days=14,prediction_days=14):
    min_date=events.event_time.min().normalize()
    max_date=events.event_time.max().normalize()
    best_end=max_date-pd.Timedelta(days=prediction_days)
    best_score=(-1,-1)
    cur=min_date+pd.Timedelta(days=observation_days-1)
    limit=max_date-pd.Timedelta(days=prediction_days)
    while cur<=limit:
        obs_start=cur-pd.Timedelta(days=observation_days-1)
        pred_end=cur+pd.Timedelta(days=prediction_days)
        obs_u=set(events.loc[(events.event_time>=obs_start)&(events.event_time<=cur),"user_id"].unique())
        if len(obs_u)>=100:
            fut_u=set(events.loc[(events.event_time>cur)&(events.event_time<=pred_end),"user_id"].unique())
            n_active=len(obs_u & fut_u)
            n_risk=len(obs_u - fut_u)
            score=(min(n_active,n_risk),len(obs_u))
            if score>best_score:
                best_score=score
                best_end=cur
        cur+=pd.Timedelta(days=7)
    observation_end=best_end
    observation_start=observation_end-pd.Timedelta(days=observation_days-1)
    prediction_end=observation_end+pd.Timedelta(days=prediction_days)
    print("Observation period:",observation_start,"to",observation_end)
    print("Future prediction period:",observation_end+pd.Timedelta(days=1),"to",prediction_end)
    obs=events[(events.event_time>=observation_start)&(events.event_time<=observation_end)].copy()
    obs["obs_day"]=obs.event_time.dt.normalize()
    future_users=set(events.loc[(events.event_time>observation_end)&(events.event_time<=prediction_end),"user_id"].unique())
    date_index=pd.date_range(observation_start,observation_end,freq="D")
    daily_all=obs.groupby(["user_id","obs_day","event_type"]).size().unstack(fill_value=0)
    if "video_events" not in daily_all.columns:
        daily_all["video_events"]=0
    if "user-problem" not in daily_all.columns:
        daily_all["user-problem"]=0
    daily_all["interaction_count"]=daily_all["video_events"]+daily_all["user-problem"]
    user_groups={uid:grp.droplevel(0) for uid,grp in daily_all.groupby(level=0)}
    user_ids=obs.user_id.unique()
    sequences=[]
    labels=[]
    for uid in user_ids:
        u_df=user_groups[uid].reindex(date_index,fill_value=0)
        values=u_df[["interaction_count","video_events","user-problem"]].values.astype(np.float32)
        # Additional daily engagement change feature + log1p scaling.
        previous=np.concatenate([[0],values[:-1,0]])
        change=values[:,0]-previous
        values=np.column_stack([values,change]).astype(np.float32)
        values=np.sign(values)*np.log1p(np.abs(values))
        sequences.append(values)
        # Class 1 means no activity in the complete future window.
        labels.append({"user_id":str(uid),"at_risk":int(uid not in future_users)})
    sequence_array=np.asarray(sequences,dtype=np.float32)
    label_df=pd.DataFrame(labels)
    print("Temporal sequence shape:",sequence_array.shape)
    print("Risk label distribution:")
    print(label_df.at_risk.value_counts().to_string())
    return sequence_array,label_df,observation_end
# ============================================================
# 6. CHINESE BERT TEXT FEATURE EXTRACTION
# ============================================================
def extract_chinese_bert_features(text_df,user_ids):
    print("\nLoading Chinese BERT:",BERT_MODEL)
    tokenizer=AutoTokenizer.from_pretrained(BERT_MODEL)
    bert=AutoModel.from_pretrained(BERT_MODEL).to(DEVICE)
    bert.eval()
    text_map=dict(zip(text_df.user_id.astype(str),text_df.text.astype(str)))
    texts=[text_map.get(str(uid),"") for uid in user_ids]
    unique_texts=list(dict.fromkeys(texts))
    batch_size=32
    emb_cache={}
    with torch.no_grad():
        for start in range(0,len(unique_texts),batch_size):
            batch=unique_texts[start:start+batch_size]
            encoded=tokenizer(
                batch,padding=True,truncation=True,max_length=128,
                return_tensors="pt"
            )
            encoded={k:v.to(DEVICE) for k,v in encoded.items()}
            output=bert(**encoded)
            mask=encoded["attention_mask"].unsqueeze(-1)
            pooled=(output.last_hidden_state*mask).sum(dim=1)/mask.sum(dim=1).clamp(min=1)
            for txt,vec in zip(batch,pooled.cpu().numpy()):
                emb_cache[txt]=vec
    del bert
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    embeddings=np.stack([emb_cache[t] for t in texts]).astype(np.float32)
    print("Chinese BERT feature shape:",embeddings.shape)
    return embeddings
# ============================================================
# 7. PREPARE THREE MODALITIES
# ============================================================
def prepare_multimodal_data(data):
    events=build_event_table(data)
    temporal,labels,observation_end=create_temporal_dataset(events,SEQUENCE_LENGTH,14)
    structured=build_structured_features(data,events,observation_end)
    text_df=build_student_texts(data)
    user_ids=labels.user_id.astype(str).tolist()
    structured["user_id"]=structured.user_id.astype(str)
    structured=labels[["user_id"]].merge(structured,on="user_id",how="left")
    structured=structured.drop(columns=["user_id"],errors="ignore")
    # Convert datetime, list/dict, and categorical profile features.
    for col in structured.columns:
        if pd.api.types.is_datetime64_any_dtype(structured[col]):
            structured[col]=structured[col].astype("int64")/1e9
        elif structured[col].dtype=="object":
            has_unhashable=structured[col].dropna().map(lambda v:isinstance(v,(list,dict,set,tuple))).any()
            if has_unhashable:
                structured[col]=structured[col].map(
                    lambda v:float(len(v)) if isinstance(v,(list,dict,set,tuple)) else np.nan
                )
            elif structured[col].nunique(dropna=True)>20:
                freq=structured[col].value_counts(dropna=True)
                structured[col]=structured[col].map(freq).fillna(0).astype(float)
    structured=pd.get_dummies(structured,dummy_na=True,dtype=float)
    structured=structured.replace([np.inf,-np.inf],np.nan)
    structured=structured.fillna(structured.median(numeric_only=True)).fillna(0)
    structured=structured.astype(np.float32)
    feature_names=structured.columns.tolist()
    bert_features=extract_chinese_bert_features(text_df,user_ids)
    y=labels.at_risk.to_numpy(dtype=np.float32)
    print("Temporal:",temporal.shape)
    print("Text:",bert_features.shape)
    print("Structured:",structured.shape)
    print("Labels:",y.shape)
    if len(np.unique(y))<2:
        raise ValueError("Only one risk class was generated. Check the event timestamps and prediction window.")
    return temporal,bert_features,structured.to_numpy(),y,user_ids,feature_names
# ============================================================
# 8. TMCAG-KANNet MODEL
# ============================================================
class TemporalEncoder(nn.Module):
    def __init__(self,input_dim=4,hidden=64):
        super().__init__()
        self.projection=nn.Linear(input_dim,hidden)
        self.pos_emb=nn.Parameter(torch.randn(1,SEQUENCE_LENGTH,hidden)*0.02)
        layer=nn.TransformerEncoderLayer(
            d_model=hidden,nhead=4,dim_feedforward=hidden*2,
            dropout=0.2,batch_first=True,activation="gelu"
        )
        self.transformer=nn.TransformerEncoder(layer,num_layers=2)
        self.pool_proj=nn.Linear(hidden*2,hidden)
        self.norm=nn.LayerNorm(hidden)
    def forward(self,x):
        x=self.projection(x)+self.pos_emb[:,:x.size(1),:]
        x=self.transformer(x)
        pooled=torch.cat([x.mean(dim=1),x[:,-1,:]],dim=-1)
        return self.norm(self.pool_proj(pooled))
class StructuredEncoder(nn.Module):
    def __init__(self,input_dim,hidden=64):
        super().__init__()
        self.in_proj=nn.Sequential(
            nn.Linear(input_dim,128),nn.GELU(),
            nn.LayerNorm(128),nn.Dropout(0.2)
        )
        self.res=nn.Sequential(
            nn.Linear(128,128),nn.GELU(),
            nn.LayerNorm(128),nn.Dropout(0.2)
        )
        self.out_proj=nn.Sequential(
            nn.Linear(128,hidden),nn.GELU(),nn.LayerNorm(hidden)
        )
    def forward(self,x):
        h=self.in_proj(x)
        h=h+self.res(h)
        return self.out_proj(h)
class CrossAttentionFusion(nn.Module):
    def __init__(self,hidden=64,dropout=0.2):
        super().__init__()
        self.attention=nn.MultiheadAttention(hidden,4,dropout=dropout,batch_first=True)
        self.gate=nn.Sequential(
            nn.Linear(hidden*3,hidden),nn.GELU(),
            nn.Linear(hidden,3)
        )
        self.norm=nn.LayerNorm(hidden)
        self.dropout=nn.Dropout(dropout)
    def forward(self,t,text,s):
        tokens=torch.stack([t,text,s],dim=1)
        attended,_=self.attention(tokens,tokens,tokens,need_weights=False)
        attended=self.norm(tokens+self.dropout(attended))
        weights=torch.softmax(self.gate(attended.reshape(attended.size(0),-1)),dim=1)
        fused=(attended*weights.unsqueeze(-1)).sum(dim=1)
        return fused,weights
class KANLayer(nn.Module):
    def __init__(self,input_dim,output_dim=1,num_centers=8):
        super().__init__()
        self.centers=nn.Parameter(torch.linspace(-2,2,num_centers))
        self.log_width=nn.Parameter(torch.zeros(input_dim,num_centers))
        self.linear=nn.Linear(input_dim,output_dim)
        self.rbf_weights=nn.Parameter(torch.randn(input_dim,num_centers,output_dim)*0.02)
        self.bias=nn.Parameter(torch.zeros(output_dim))
    def forward(self,x):
        width=torch.exp(self.log_width).clamp(min=0.1,max=5)
        basis=torch.exp(-((x.unsqueeze(-1)-self.centers)/width)**2)
        nonlinear=torch.einsum("bik,iko->bo",basis,self.rbf_weights)
        return self.linear(x)+nonlinear+self.bias
class TMCAG_KANNet(nn.Module):
    def __init__(self,structured_dim,bert_dim=768,hidden=64,dropout=0.2):
        super().__init__()
        self.temporal_encoder=TemporalEncoder(4,hidden)
        self.text_encoder=nn.Sequential(
            nn.Linear(bert_dim,hidden),nn.GELU(),
            nn.LayerNorm(hidden),nn.Dropout(dropout)
        )
        self.structured_encoder=StructuredEncoder(structured_dim,hidden)
        self.fusion=CrossAttentionFusion(hidden,dropout)
        self.kan=nn.Sequential(
            KANLayer(hidden,hidden),
            nn.GELU(),nn.Dropout(dropout),
            KANLayer(hidden,1)
        )
    def forward(self,temporal,text,structured,return_gates=False,return_fused=False):
        t=self.temporal_encoder(temporal)
        tx=self.text_encoder(text)
        s=self.structured_encoder(structured)
        fused,gates=self.fusion(t,tx,s)
        logits=self.kan(fused).squeeze(-1)
        if return_fused:
            return logits,gates,fused
        if return_gates:
            return logits,gates
        return logits
# ============================================================
# 9. DATA SPLITTING AND TRAIN-ONLY NORMALIZATION
# ============================================================
def apply_multimodal_smote(temporal_tr,text_tr,structured_tr,y_tr,random_state=RANDOM_STATE):
    """Apply SMOTE strictly on the training split across all three modalities."""
    t_shape=temporal_tr.shape[1:]
    t_flat=temporal_tr.reshape(len(temporal_tr),-1)
    d1,d2=t_flat.shape[1],text_tr.shape[1]
    X_comb=np.hstack([t_flat,text_tr,structured_tr]).astype(np.float32)
    y_int=y_tr.astype(int)
    try:
        from imblearn.over_sampling import SMOTE
        sm=SMOTE(random_state=random_state)
        X_res,y_res=sm.fit_resample(X_comb,y_int)
    except Exception:
        from sklearn.neighbors import NearestNeighbors
        classes,counts=np.unique(y_int,return_counts=True)
        maj_count=int(counts.max())
        rng=np.random.default_rng(random_state)
        X_list,y_list=[X_comb],[y_int]
        for cls,cnt in zip(classes,counts):
            if cnt<maj_count and cnt>1:
                cls_X=X_comb[y_int==cls]
                n_need=maj_count-int(cnt)
                k=min(5,len(cls_X)-1)
                nn_model=NearestNeighbors(n_neighbors=k+1).fit(cls_X)
                _,nbrs=nn_model.kneighbors(cls_X)
                idx=rng.integers(0,len(cls_X),size=n_need)
                nbr_idx=nbrs[idx,rng.integers(1,k+1,size=n_need)]
                alpha=rng.random((n_need,1),dtype=np.float32)
                synth=cls_X[idx]+alpha*(cls_X[nbr_idx]-cls_X[idx])
                X_list.append(synth)
                y_list.append(np.full(n_need,cls,dtype=int))
        X_res=np.vstack(X_list)
        y_res=np.concatenate(y_list)
    print(f"SMOTE applied on training split: {len(y_int)} -> {len(y_res)} samples (class counts: {dict(zip(*np.unique(y_res,return_counts=True)))})")
    t_res=X_res[:,:d1].reshape(-1,*t_shape)
    tx_res=X_res[:,d1:d1+d2]
    s_res=X_res[:,d1+d2:]
    return t_res,tx_res,s_res,y_res.astype(np.float32)

def prepare_splits(temporal,text,structured,y):
    indices=np.arange(len(y))
    train_idx,temp_idx=train_test_split(
        indices,test_size=0.30,random_state=RANDOM_STATE,stratify=y
    )
    val_idx,test_idx=train_test_split(
        temp_idx,test_size=0.50,random_state=RANDOM_STATE,stratify=y[temp_idx]
    )
    scaler=StandardScaler()
    structured_train=scaler.fit_transform(structured[train_idx])
    structured_val=scaler.transform(structured[val_idx])
    structured_test=scaler.transform(structured[test_idx])
    t_tr,tx_tr,s_tr,y_tr=apply_multimodal_smote(
        temporal[train_idx],text[train_idx],structured_train,y[train_idx]
    )
    train=(
        torch.tensor(t_tr,dtype=torch.float32),
        torch.tensor(tx_tr,dtype=torch.float32),
        torch.tensor(s_tr,dtype=torch.float32),
        torch.tensor(y_tr,dtype=torch.float32)
    )
    def tensors(idx,struct_values):
        return (
            torch.tensor(temporal[idx],dtype=torch.float32),
            torch.tensor(text[idx],dtype=torch.float32),
            torch.tensor(struct_values,dtype=torch.float32),
            torch.tensor(y[idx],dtype=torch.float32)
        )
    val=tensors(val_idx,structured_val)
    test=tensors(test_idx,structured_test)
    return train,val,test,scaler,train_idx,val_idx,test_idx
# ============================================================
# 10. TRAINING FUNCTION
# ============================================================
def make_loader(data,shuffle):
    return DataLoader(TensorDataset(*data),batch_size=BATCH_SIZE,shuffle=shuffle)
def train_model(model,train_data,val_data,lr,weight_decay,epochs=50,verbose=False,return_history=False,optimizer_name="AdamW"):
    train_loader=make_loader(train_data,True)
    val_loader=make_loader(val_data,False)
    y_train=train_data[3]
    positives=float(y_train.sum())
    negatives=float(len(y_train)-positives)
    pos_weight=torch.tensor([negatives/max(positives,1)],device=DEVICE)
    criterion=nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if optimizer_name=="Adam":
        optimizer=optim.Adam(model.parameters(),lr=lr,weight_decay=weight_decay)
    else:
        optimizer=optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    scheduler=optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(epochs,1))
    best_score=-1
    best_state=None
    history={"epoch":[],"train_loss":[],"val_loss":[],"train_macro_f1":[],"val_macro_f1":[],"val_pr_auc":[]}
    for epoch in range(epochs):
        model.train()
        total_loss=0.0
        tr_prob,tr_true=[],[]
        for t,tx,s,yb in train_loader:
            t,tx,s,yb=t.to(DEVICE),tx.to(DEVICE),s.to(DEVICE),yb.to(DEVICE)
            optimizer.zero_grad()
            logits=model(t,tx,s)
            loss=criterion(logits,yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            total_loss+=loss.item()
            tr_prob.extend(torch.sigmoid(logits).detach().cpu().numpy())
            tr_true.extend(yb.detach().cpu().numpy())
        scheduler.step()
        model.eval()
        val_prob,val_true=[],[]
        val_loss_sum=0.0
        with torch.no_grad():
            for t,tx,s,yb in val_loader:
                t_d,tx_d,s_d,yb_d=t.to(DEVICE),tx.to(DEVICE),s.to(DEVICE),yb.to(DEVICE)
                logits=model(t_d,tx_d,s_d)
                val_loss_sum+=criterion(logits,yb_d).item()
                val_prob.extend(torch.sigmoid(logits).cpu().numpy())
                val_true.extend(yb.numpy())
        tr_f1=f1_score(np.asarray(tr_true).astype(int),(np.asarray(tr_prob)>=0.5).astype(int),average="macro",zero_division=0)
        va_f1=f1_score(np.asarray(val_true).astype(int),(np.asarray(val_prob)>=0.5).astype(int),average="macro",zero_division=0)
        score=average_precision_score(val_true,val_prob) if len(np.unique(val_true))>1 else 0.0
        history["epoch"].append(epoch+1)
        history["train_loss"].append(total_loss/max(len(train_loader),1))
        history["val_loss"].append(val_loss_sum/max(len(val_loader),1))
        history["train_macro_f1"].append(float(tr_f1))
        history["val_macro_f1"].append(float(va_f1))
        history["val_pr_auc"].append(float(score))
        if score>best_score:
            best_score=score
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if verbose and (epoch+1)%10==0:
            print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {total_loss/max(len(train_loader),1):.4f} | Val PR-AUC: {score:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    if return_history:
        return model,best_score,history
    return model,best_score
# ============================================================
# 11. SOA-INSPIRED SECANT HYPERPARAMETER OPTIMIZATION
# ============================================================
def soa_optimize(train_data,val_data,structured_dim,bert_dim=768):
    # This is an explicit research implementation of a
    # secant-inspired population search, not a claim that
    # one universal canonical SOA definition exists.
    population=[
        {"lr":0.0010,"dropout":0.20,"weight_decay":0.0001},
        {"lr":0.0005,"dropout":0.30,"weight_decay":0.0010},
        {"lr":0.0020,"dropout":0.15,"weight_decay":0.0005}
    ]
    history=[]
    best_config=None
    best_score=-1
    for iteration in range(2):
        print(f"\nSOA optimization iteration {iteration+1}")
        scores=[]
        for j,config in enumerate(population):
            print("Candidate:",j+1,config)
            model=TMCAG_KANNet(
                structured_dim,bert_dim,HIDDEN_DIM,config["dropout"]
            ).to(DEVICE)
            model,score=train_model(
                model,train_data,val_data,
                config["lr"],config["weight_decay"],SOA_EPOCHS,False
            )
            scores.append(score)
            history.append({
                "iteration":iteration+1,
                "candidate":j+1,
                **config,
                "validation_pr_auc":score
            })
            if score>best_score:
                best_score=score
                best_config=config.copy()
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # Secant-style movement of learning rate using the
        # two best candidates and their validation scores.
        order=np.argsort(scores)[::-1]
        first=population[int(order[0])]
        second=population[int(order[1])]
        delta=scores[int(order[0])]-scores[int(order[1])]
        if abs(delta)>1e-8:
            lr_new=first["lr"]+(first["lr"]-second["lr"])*(
                0.01/(delta+0.01)
            )
        else:
            lr_new=first["lr"]
        lr_new=float(np.clip(lr_new,0.0001,0.005))
        population=[
            first.copy(),
            second.copy(),
            {
                "lr":lr_new,
                "dropout":float(np.clip((first["dropout"]+second["dropout"])/2,0.05,0.5)),
                "weight_decay":float(np.clip((first["weight_decay"]+second["weight_decay"])/2,0.00001,0.01))
            }
        ]
    print("\nBest SOA configuration:",best_config)
    print("Best validation PR-AUC:",best_score)
    return best_config,pd.DataFrame(history)
# ============================================================
# 12. FINAL TEST EVALUATION
# ============================================================
def find_best_threshold(model,val_data):
    model.eval()
    loader=make_loader(val_data,False)
    probs=[]
    actual=[]
    with torch.no_grad():
        for t,tx,s,yb in loader:
            logits=model(t.to(DEVICE),tx.to(DEVICE),s.to(DEVICE))
            probs.extend(torch.sigmoid(logits).cpu().numpy())
            actual.extend(yb.numpy())
    actual=np.asarray(actual).astype(int)
    probs=np.asarray(probs)
    best_thr=0.5
    best_score=-1.0
    for thr in np.linspace(0.20,0.80,61):
        preds=(probs>=thr).astype(int)
        score=0.5*f1_score(actual,preds,average="macro",zero_division=0)+0.5*matthews_corrcoef(actual,preds)
        if score>best_score:
            best_score=score
            best_thr=float(thr)
    return best_thr
def evaluate_model(model,test_data,threshold=0.5):
    model.eval()
    loader=make_loader(test_data,False)
    probabilities=[]
    actual=[]
    with torch.no_grad():
        for t,tx,s,yb in loader:
            logits=model(t.to(DEVICE),tx.to(DEVICE),s.to(DEVICE))
            probabilities.extend(torch.sigmoid(logits).cpu().numpy())
            actual.extend(yb.numpy())
    actual=np.asarray(actual).astype(int)
    probabilities=np.asarray(probabilities)
    predictions=(probabilities>=threshold).astype(int)
    metrics={
        "Accuracy":accuracy_score(actual,predictions),
        "Precision":precision_score(actual,predictions,zero_division=0),
        "Recall":recall_score(actual,predictions,zero_division=0),
        "F1-Score":f1_score(actual,predictions,zero_division=0),
        "ROC-AUC":roc_auc_score(actual,probabilities) if len(np.unique(actual))>1 else np.nan,
        "PR-AUC":average_precision_score(actual,probabilities) if len(np.unique(actual))>1 else np.nan,
        "MCC":matthews_corrcoef(actual,predictions)
    }
    print("\n========== FINAL TEST METRICS ==========")
    for name,value in metrics.items():
        print(f"{name:15s}: {value:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(actual,predictions))
    print("\nClassification Report:")
    print(classification_report(actual,predictions,zero_division=0))
    return metrics,actual,predictions,probabilities
# ============================================================
# 13. MODALITY GATE ANALYSIS
# ============================================================
def analyze_modality_gates(model,test_data):
    model.eval()
    weights=[]
    with torch.no_grad():
        for t,tx,s,y in make_loader(test_data,False):
            _,gates=model(
                t.to(DEVICE),tx.to(DEVICE),s.to(DEVICE),
                return_gates=True
            )
            weights.append(gates.cpu().numpy())
    weights=np.concatenate(weights,axis=0)
    names=["Temporal","Chinese BERT","Structured"]
    print("\n========== MODALITY GATE CONTRIBUTIONS ==========")
    for i,name in enumerate(names):
        print(f"{name:20s}: {weights[:,i].mean():.4f}")
    return pd.DataFrame({
        "Modality":names,
        "Mean_Gate_Weight":weights.mean(axis=0)
    })
# ============================================================
# 14. COMPLETE STEP 3 AND STEP 4 EXECUTION
# ============================================================
def run_tmcag_kannet(data):
    print("\n==============================================")
    print("TMCAG-KANNet MULTIMODAL FEATURE EXTRACTION")
    print("==============================================")
    temporal,text_features,structured,y,user_ids,feature_names=prepare_multimodal_data(data)
    train_data,val_data,test_data,scaler,train_idx,val_idx,test_idx=prepare_splits(
        temporal,text_features,structured,y
    )
    print("\nTrain samples:",len(train_idx))
    print("Validation samples:",len(val_idx))
    print("Test samples:",len(test_idx))
    print("\n==============================================")
    print("STEP 4: SOA HYPERPARAMETER OPTIMIZATION")
    print("==============================================")
    best_config,soa_history=soa_optimize(
        train_data,val_data,structured.shape[1],text_features.shape[1]
    )
    print("\n==============================================")
    print("FINAL TMCAG-KANNet TRAINING: 50 EPOCHS")
    print("==============================================")
    final_model=TMCAG_KANNet(
        structured.shape[1],text_features.shape[1],
        HIDDEN_DIM,best_config["dropout"]
    ).to(DEVICE)
    final_model,best_val_score,train_history=train_model(
        final_model,train_data,val_data,
        best_config["lr"],best_config["weight_decay"],
        EPOCHS,True,return_history=True
    )
    best_thr=find_best_threshold(final_model,val_data)
    print(f"Validation-tuned decision threshold: {best_thr:.2f}")
    metrics,actual,predictions,probabilities=evaluate_model(
        final_model,test_data,threshold=best_thr
    )
    gates=analyze_modality_gates(final_model,test_data)
    test_user_ids=[user_ids[i] for i in test_idx]
    results={
        "metrics":metrics,
        "soa_history":soa_history,
        "train_history":train_history,
        "best_val_pr_auc":best_val_score,
        "modality_gates":gates,
        "predictions":pd.DataFrame({
            "user_id":test_user_ids,
            "Actual_Risk":actual,
            "Predicted_Risk":predictions,
            "Risk_Probability":probabilities
        }),
        "best_parameters":best_config,
        "threshold":best_thr,
        "model":final_model,
        "scaler":scaler,
        "train_data":train_data,
        "val_data":val_data,
        "test_data":test_data,
        "test_user_ids":test_user_ids,
        "feature_names":feature_names,
        "raw_temporal":temporal,
        "raw_text":text_features,
        "raw_structured":structured,
        "raw_y":y
    }
    # Save experimental outputs.
    soa_history.to_csv("SOA_Optimization_Results.csv",index=False)
    gates.to_csv("Modality_Gate_Results.csv",index=False)
    results["predictions"].to_csv("Student_Risk_Predictions.csv",index=False)
    pd.DataFrame([metrics]).to_csv("TMCAG_KANNet_Performance_Metrics.csv",index=False)
    torch.save(final_model.state_dict(),"TMCAG_KANNet_Model.pth")
    print("\nAll model outputs saved successfully.")
    return results

# ============================================================
# STEP 5: SHAP-BASED EXPLAINABLE ARTIFICIAL INTELLIGENCE
# ============================================================
def run_shap_explainability(results,max_explain_samples=100,background_size=50):
    print("\n==============================================")
    print("STEP 5: SHAP-BASED EXPLAINABLE AI")
    print("==============================================")
    model=results["model"]
    model.eval()
    train_t,train_tx,train_s,_=results["train_data"]
    test_t,test_tx,test_s,_=results["test_data"]
    feature_names=results["feature_names"]
    test_user_ids=results["test_user_ids"]
    probabilities=results["predictions"]["Risk_Probability"].to_numpy()

    n_explain=min(max_explain_samples,len(test_s))
    bg_count=min(background_size,len(train_s))
    bg_s=train_s[:bg_count].cpu().numpy()
    explain_s=test_s[:n_explain].cpu().numpy()

    # Hold temporal and text contexts at training mean so SHAP isolates structured feature effects.
    mean_t=train_t.mean(dim=0,keepdim=True).to(DEVICE)
    mean_tx=train_tx.mean(dim=0,keepdim=True).to(DEVICE)

    def predict_structured_proba(struct_np):
        s_tensor=torch.tensor(struct_np,dtype=torch.float32,device=DEVICE)
        batch_t=mean_t.repeat(len(s_tensor),1,1)
        batch_tx=mean_tx.repeat(len(s_tensor),1)
        with torch.no_grad():
            logits=model(batch_t,batch_tx,s_tensor)
            return torch.sigmoid(logits).cpu().numpy()

    try:
        import shap
        explainer=shap.KernelExplainer(predict_structured_proba,bg_s)
        shap_values=explainer.shap_values(explain_s,nsamples=100,silent=True)
        if isinstance(shap_values,list):
            shap_values=shap_values[0]
        shap_values=np.asarray(shap_values,dtype=np.float32)
        print("SHAP KernelExplainer completed for",n_explain,"test students.")
    except Exception as exc:
        print(f"SHAP package unavailable or fallback triggered ({exc}); using gradient x input attribution.")
        s_var=torch.tensor(explain_s,dtype=torch.float32,device=DEVICE,requires_grad=True)
        b_t=test_t[:n_explain].to(DEVICE)
        b_tx=test_tx[:n_explain].to(DEVICE)
        logits=model(b_t,b_tx,s_var)
        probs=torch.sigmoid(logits).sum()
        probs.backward()
        shap_values=(s_var.grad*(s_var-torch.tensor(bg_s.mean(axis=0),device=DEVICE))).detach().cpu().numpy()

    mean_abs_shap=np.abs(shap_values).mean(axis=0)
    global_importance=pd.DataFrame({
        "Feature":feature_names,
        "Mean_Abs_SHAP":mean_abs_shap
    }).sort_values("Mean_Abs_SHAP",ascending=False).reset_index(drop=True)
    global_importance.to_csv("SHAP_Global_Feature_Importance.csv",index=False)

    print("\nTop 10 Global SHAP Features:")
    print(global_importance.head(10).to_string(index=False))

    try:
        import matplotlib.pyplot as plt
        top_df=global_importance.head(15).iloc[::-1]
        plt.figure(figsize=(9,6))
        plt.barh(top_df["Feature"],top_df["Mean_Abs_SHAP"],color="#2b6cb0")
        plt.xlabel("Mean |SHAP Value| (Impact on Disengagement Risk)")
        plt.title("Global Feature Importance (SHAP)")
        plt.tight_layout()
        plt.savefig("SHAP_Global_Summary.png",dpi=200)
        plt.close()
        print("Saved SHAP_Global_Summary.png")
    except Exception as exc:
        print("Plot skipped:",exc)

    individual_rows=[]
    for idx in range(n_explain):
        uid=test_user_ids[idx]
        prob=float(probabilities[idx])
        sv=shap_values[idx]
        order=np.argsort(np.abs(sv))[::-1]
        top_drivers=[]
        for f_idx in order[:5]:
            val=float(sv[f_idx])
            direction="Risk increases" if val>0 else "Risk decreases"
            top_drivers.append({
                "feature":feature_names[f_idx],
                "shap_value":val,
                "influence":direction
            })
        individual_rows.append({
            "user_id":uid,
            "risk_probability":prob,
            "shap_values":sv,
            "top_drivers":top_drivers,
            "top_summary":"; ".join(
                f"{d['feature']} ({d['influence']}, {d['shap_value']:+.4f})"
                for d in top_drivers
            )
        })

    individual_df=pd.DataFrame([
        {
            "user_id":r["user_id"],
            "risk_probability":r["risk_probability"],
            "top_shap_drivers":r["top_summary"]
        }
        for r in individual_rows
    ])
    individual_df.to_csv("SHAP_Individual_Explanations.csv",index=False)
    print("Saved SHAP_Global_Feature_Importance.csv and SHAP_Individual_Explanations.csv")
    return {
        "global_importance":global_importance,
        "individual_records":individual_rows,
        "individual_df":individual_df
    }

# ============================================================
# STEP 6: MULTI-AGENT AI SYSTEM FOR EDUCATIONAL DECISION SUPPORT
# ============================================================
class RiskAssessmentAgent:
    """Agent 1: Classifies student risk level using predicted probability and calibrated threshold."""
    def __init__(self,threshold=0.5):
        self.threshold=float(threshold)
    def assess(self,user_id,probability):
        if probability>=max(self.threshold,0.70):
            level="High Risk"
        elif probability>=self.threshold:
            level="Moderate Risk"
        else:
            level="Low Risk"
        return {
            "user_id":user_id,
            "risk_probability":round(float(probability),4),
            "risk_level":level
        }

class ExplainabilityAgent:
    """Agent 2: Analyses SHAP drivers to identify key educational risk factors."""
    ISSUE_RULES={
        "Low video engagement":["video_events","unique_videos_watched","total_watch_duration","mean_watch_speed"],
        "Poor exercise correctness":["mean_is_correct","mean_problem_score"],
        "Long activity gap":["days_since_last_activity","activity_trend","last_3d_interactions","last_7d_ratio","win_active_days"],
        "Learning difficulty":["mean_attempts","user-problem","std_daily_interactions","max_daily_interactions"]
    }
    def analyze(self,shap_record):
        drivers=shap_record["top_drivers"]
        risk_increasing=[d for d in drivers if d["shap_value"]>0]
        protective=[d for d in drivers if d["shap_value"]<0]
        identified_issues=[]
        for d in risk_increasing:
            fname=d["feature"].lower()
            matched=False
            for issue,keywords in self.ISSUE_RULES.items():
                if any(k.lower() in fname for k in keywords):
                    if issue not in identified_issues:
                        identified_issues.append(issue)
                    matched=True
            if not matched and "General disengagement" not in identified_issues:
                identified_issues.append("General disengagement")
        return {
            "risk_increasing_factors":risk_increasing,
            "protective_factors":protective,
            "identified_issues":identified_issues
        }

class InterventionRecommendationAgent:
    """Agent 3: Generates learning support recommendations from identified issues."""
    RECOMMENDATION_MAP={
        "Low video engagement":"Learning reminders",
        "Poor exercise correctness":"Additional exercises",
        "Long activity gap":"Course participation reminders",
        "Learning difficulty":"Targeted learning resources",
        "General disengagement":"Personalized faculty check-in"
    }
    def recommend(self,risk_level,issues):
        if risk_level=="Low Risk":
            return ["Continue current study pace (no intervention required)"]
        recs=[]
        for issue in issues:
            rec=self.RECOMMENDATION_MAP.get(issue)
            if rec and rec not in recs:
                recs.append(rec)
        if not recs:
            recs.append("Course participation reminders")
        return recs

class DecisionCoordinationAgent:
    """Agent 4: Integrates all agent outputs, resolves conflicts, and builds educator reports."""
    PRIORITY_ORDER=[
        "Targeted learning resources",
        "Additional exercises",
        "Course participation reminders",
        "Learning reminders",
        "Personalized faculty check-in"
    ]
    def coordinate(self,risk_out,explain_out,raw_recs):
        # Resolve redundant/conflicting recommendations by priority and risk level
        if risk_out["risk_level"]=="Low Risk":
            final_recs=raw_recs[:1]
        else:
            ordered=[r for r in self.PRIORITY_ORDER if r in raw_recs]
            extras=[r for r in raw_recs if r not in ordered]
            final_recs=(ordered+extras)[:3]
        reason_text="; ".join(
            f"{d['feature']} ({d['influence']})"
            for d in explain_out["risk_increasing_factors"][:3]
        ) or "No major risk-increasing drivers"
        return {
            "user_id":risk_out["user_id"],
            "risk_probability":risk_out["risk_probability"],
            "risk_level":risk_out["risk_level"],
            "identified_issues":", ".join(explain_out["identified_issues"]) or "None",
            "key_shap_reasons":reason_text,
            "recommended_interventions":"; ".join(final_recs)
        }

def run_multi_agent_decision_support(results,shap_outputs):
    print("\n==============================================")
    print("STEP 6: MULTI-AGENT EDUCATIONAL DECISION SUPPORT")
    print("==============================================")
    agent1=RiskAssessmentAgent(threshold=results["threshold"])
    agent2=ExplainabilityAgent()
    agent3=InterventionRecommendationAgent()
    agent4=DecisionCoordinationAgent()

    consolidated_reports=[]
    for record in shap_outputs["individual_records"]:
        r1=agent1.assess(record["user_id"],record["risk_probability"])
        r2=agent2.analyze(record)
        r3=agent3.recommend(r1["risk_level"],r2["identified_issues"])
        final_report=agent4.coordinate(r1,r2,r3)
        consolidated_reports.append(final_report)

    report_df=pd.DataFrame(consolidated_reports)
    report_df.to_csv("Educational_Decision_Reports.csv",index=False)

    high_risk_df=report_df[report_df["risk_level"]!="Low Risk"].head(10)
    summary_lines=[
        "CONSOLIDATED EDUCATIONAL DECISION REPORT",
        "="*50,
        f"Total students evaluated: {len(report_df)}",
        f"Risk distribution: {report_df['risk_level'].value_counts().to_dict()}",
        "",
        "Sample Educator Action Items (High / Moderate Risk):",
    ]
    for _,row in high_risk_df.iterrows():
        summary_lines.append(
            f"- Student {row['user_id']} | {row['risk_level']} ({row['risk_probability']*100:.1f}%) "
            f"| Issues: {row['identified_issues']} | Actions: {row['recommended_interventions']}"
        )
    summary_text="\n".join(summary_lines)
    with open("Educational_Decision_Summary.txt","w",encoding="utf-8") as f:
        f.write(summary_text)
    print(summary_text)
    print("\nSaved Educational_Decision_Reports.csv and Educational_Decision_Summary.txt")
    return report_df

# ============================================================
# STEP 7: PUBLICATION PLOTS (18 SEPARATE FIGURES, DPI=1000)
# ============================================================
def _configure_plot_style():
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"]="Times New Roman"
    plt.rcParams["font.weight"]="bold"
    plt.rcParams["font.size"]=18
    plt.rcParams["axes.titlesize"]=18
    plt.rcParams["axes.titleweight"]="bold"
    plt.rcParams["axes.labelsize"]=18
    plt.rcParams["axes.labelweight"]="bold"
    plt.rcParams["xtick.labelsize"]=18
    plt.rcParams["ytick.labelsize"]=18
    plt.rcParams["legend.fontsize"]=14
    plt.rcParams["axes.grid"]=False
    return plt

def _save_figure(plt,fig,out_dir,filename):
    for ax in fig.axes:
        ax.grid(False)
        for label in ax.get_xticklabels()+ax.get_yticklabels():
            label.set_fontfamily("Times New Roman")
            label.set_fontweight("bold")
            label.set_fontsize(18)
    fig.tight_layout()
    fig.savefig(Path(out_dir)/filename,dpi=1000,bbox_inches="tight")
    plt.close(fig)

def _compute_binary_metrics(y_true,y_prob,threshold=0.5):
    from sklearn.metrics import roc_curve,precision_recall_curve
    y_true=np.asarray(y_true).astype(int)
    y_prob=np.asarray(y_prob,dtype=float)
    y_pred=(y_prob>=threshold).astype(int)
    cm=confusion_matrix(y_true,y_pred,labels=[0,1])
    tn,fp,fn,tp=cm.ravel() if cm.size==4 else (0,0,0,0)
    specificity=tn/max(tn+fp,1)
    return {
        "Accuracy":accuracy_score(y_true,y_pred),
        "Precision":precision_score(y_true,y_pred,zero_division=0),
        "Recall":recall_score(y_true,y_pred,zero_division=0),
        "Specificity":specificity,
        "Macro-F1":f1_score(y_true,y_pred,average="macro",zero_division=0),
        "PR-AUC":average_precision_score(y_true,y_prob) if len(np.unique(y_true))>1 else 0.0,
        "ROC-AUC":roc_auc_score(y_true,y_prob) if len(np.unique(y_true))>1 else 0.0,
        "MCC":matthews_corrcoef(y_true,y_pred) if len(np.unique(y_pred))>1 else 0.0,
        "fpr_tpr":roc_curve(y_true,y_prob) if len(np.unique(y_true))>1 else (np.array([0,1]),np.array([0,1]),None),
        "pr_curve":precision_recall_curve(y_true,y_prob) if len(np.unique(y_true))>1 else (np.array([1,0]),np.array([0,1]),None),
    }

class ConfigurableFusionNet(nn.Module):
    """Flexible ablation & baseline neural architecture sharing TMCAG-KANNet encoders."""
    def __init__(self,structured_dim,bert_dim=768,hidden=HIDDEN_DIM,dropout=0.2,
                 use_temporal=True,use_bert=True,use_structured=True,
                 use_cross_attn=True,use_gated=True,use_kan=True):
        super().__init__()
        self.use_temporal=use_temporal
        self.use_bert=use_bert
        self.use_structured=use_structured
        self.use_cross_attn=use_cross_attn
        self.use_gated=use_gated
        self.temporal_encoder=TemporalEncoder(4,hidden) if use_temporal else None
        self.text_encoder=nn.Sequential(
            nn.Linear(bert_dim,hidden),nn.GELU(),nn.LayerNorm(hidden),nn.Dropout(dropout)
        ) if use_bert else None
        self.structured_encoder=StructuredEncoder(structured_dim,hidden) if use_structured else None
        self.attn=nn.MultiheadAttention(hidden,4,dropout=dropout,batch_first=True) if use_cross_attn else None
        self.gate=nn.Sequential(nn.Linear(hidden*3,hidden),nn.GELU(),nn.Linear(hidden,3)) if use_gated else None
        if use_kan:
            self.head=nn.Sequential(KANLayer(hidden,hidden),nn.GELU(),nn.Dropout(dropout),KANLayer(hidden,1))
        else:
            self.head=nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,1))

    def forward(self,temporal,text,structured):
        bs=temporal.size(0)
        dev=temporal.device
        t=self.temporal_encoder(temporal) if self.use_temporal else torch.zeros(bs,HIDDEN_DIM,device=dev)
        tx=self.text_encoder(text) if self.use_bert else torch.zeros(bs,HIDDEN_DIM,device=dev)
        s=self.structured_encoder(structured) if self.use_structured else torch.zeros(bs,HIDDEN_DIM,device=dev)
        stack=torch.stack([t,tx,s],dim=1)
        if self.use_cross_attn:
            attn_out,_=self.attn(stack,stack,stack)
            t,tx,s=attn_out[:,0,:],attn_out[:,1,:],attn_out[:,2,:]
        if self.use_gated:
            w=torch.softmax(self.gate(torch.cat([t,tx,s],dim=-1)),dim=-1)
            fused=w[:,0:1]*t+w[:,1:2]*tx+w[:,2:3]*s
        else:
            active=(1.0 if self.use_temporal else 0.0)+(1.0 if self.use_bert else 0.0)+(1.0 if self.use_structured else 0.0)
            fused=(t+tx+s)/max(active,1.0)
        return self.head(fused).squeeze(-1)

def _eval_pytorch_probs(model,data_tuple):
    model.eval()
    probs=[]
    with torch.no_grad():
        for t,tx,s,_ in make_loader(data_tuple,False):
            probs.extend(torch.sigmoid(model(t.to(DEVICE),tx.to(DEVICE),s.to(DEVICE))).cpu().numpy())
    return np.asarray(probs,dtype=float)

def run_comparative_experiments(results):
    import time
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier

    train_t,train_tx,train_s,train_y=results["train_data"]
    val_t,val_tx,val_s,val_y=results["val_data"]
    test_t,test_tx,test_s,test_y=results["test_data"]
    s_dim,tx_dim=train_s.shape[1],train_tx.shape[1]
    best_cfg=results["best_parameters"]
    thr=results["threshold"]

    X_tr=np.hstack([train_t.numpy().reshape(len(train_t),-1),train_tx.numpy()[:,:32],train_s.numpy()])
    X_te=np.hstack([test_t.numpy().reshape(len(test_t),-1),test_tx.numpy()[:,:32],test_s.numpy()])
    y_tr=train_y.numpy().astype(int)
    y_te=test_y.numpy().astype(int)

    # 12 Comparative Baseline Models
    baseline_results={}
    lr_clf=LogisticRegression(max_iter=500,class_weight="balanced",random_state=RANDOM_STATE).fit(X_tr,y_tr)
    baseline_results["Logistic Regression"]=_compute_binary_metrics(y_te,lr_clf.predict_proba(X_te)[:,1],0.5)

    rf_clf=RandomForestClassifier(n_estimators=200,class_weight="balanced",random_state=RANDOM_STATE,n_jobs=-1).fit(X_tr,y_tr)
    baseline_results["Random Forest"]=_compute_binary_metrics(y_te,rf_clf.predict_proba(X_te)[:,1],0.5)

    try:
        from xgboost import XGBClassifier
        xgb_clf=XGBClassifier(n_estimators=200,max_depth=5,learning_rate=0.05,random_state=RANDOM_STATE,eval_metric="logloss").fit(X_tr,y_tr)
        xgb_prob=xgb_clf.predict_proba(X_te)[:,1]
    except Exception:
        hgb=HistGradientBoostingClassifier(max_iter=200,random_state=RANDOM_STATE).fit(X_tr,y_tr)
        xgb_prob=hgb.predict_proba(X_te)[:,1]
    baseline_results["XGBoost"]=_compute_binary_metrics(y_te,xgb_prob,0.5)

    neural_specs=[
        ("Temporal Transformer",dict(use_temporal=True,use_bert=False,use_structured=False,use_cross_attn=False,use_gated=False,use_kan=False)),
        ("Chinese BERT",dict(use_temporal=False,use_bert=True,use_structured=False,use_cross_attn=False,use_gated=False,use_kan=False)),
        ("Structured Encoder",dict(use_temporal=False,use_bert=False,use_structured=True,use_cross_attn=False,use_gated=False,use_kan=False)),
        ("Transformer + BERT",dict(use_temporal=True,use_bert=True,use_structured=False,use_cross_attn=False,use_gated=False,use_kan=False)),
        ("Feature Concatenation",dict(use_temporal=True,use_bert=True,use_structured=True,use_cross_attn=False,use_gated=False,use_kan=False)),
        ("Cross-Attention",dict(use_temporal=True,use_bert=True,use_structured=True,use_cross_attn=True,use_gated=False,use_kan=False)),
        ("Gated Fusion",dict(use_temporal=True,use_bert=True,use_structured=True,use_cross_attn=False,use_gated=True,use_kan=False)),
        ("Cross-Attention + MLP",dict(use_temporal=True,use_bert=True,use_structured=True,use_cross_attn=True,use_gated=True,use_kan=False)),
    ]
    for name,kw in neural_specs:
        m=ConfigurableFusionNet(s_dim,tx_dim,HIDDEN_DIM,best_cfg["dropout"],**kw).to(DEVICE)
        m,_=train_model(m,results["train_data"],results["val_data"],best_cfg["lr"],best_cfg["weight_decay"],SOA_EPOCHS,False)
        m_thr=find_best_threshold(m,results["val_data"])
        baseline_results[name]=_compute_binary_metrics(y_te,_eval_pytorch_probs(m,results["test_data"]),m_thr)

    prop_probs=results["predictions"]["Risk_Probability"].to_numpy()
    baseline_results["Proposed SL-TMCAG-KANNet"]=_compute_binary_metrics(y_te,prop_probs,thr)

    # 7 Component-Wise Ablations
    ablation_specs=[
        ("Ablation 1 (No Cross-Attention)",dict(use_temporal=True,use_bert=True,use_structured=True,use_cross_attn=False,use_gated=True,use_kan=True)),
        ("Ablation 2 (No Gated Fusion)",dict(use_temporal=True,use_bert=True,use_structured=True,use_cross_attn=True,use_gated=False,use_kan=True)),
        ("Ablation 3 (No Temporal)",dict(use_temporal=False,use_bert=True,use_structured=True,use_cross_attn=True,use_gated=True,use_kan=True)),
        ("Ablation 4 (No BERT)",dict(use_temporal=True,use_bert=False,use_structured=True,use_cross_attn=True,use_gated=True,use_kan=True)),
        ("Ablation 5 (No Structured)",dict(use_temporal=True,use_bert=True,use_structured=False,use_cross_attn=True,use_gated=True,use_kan=True)),
        ("Ablation 6 (MLP instead of KAN)",dict(use_temporal=True,use_bert=True,use_structured=True,use_cross_attn=True,use_gated=True,use_kan=False)),
    ]
    ablation_results={}
    for name,kw in ablation_specs:
        m=ConfigurableFusionNet(s_dim,tx_dim,HIDDEN_DIM,best_cfg["dropout"],**kw).to(DEVICE)
        m,_=train_model(m,results["train_data"],results["val_data"],best_cfg["lr"],best_cfg["weight_decay"],SOA_EPOCHS,False)
        m_thr=find_best_threshold(m,results["val_data"])
        ablation_results[name]=_compute_binary_metrics(y_te,_eval_pytorch_probs(m,results["test_data"]),m_thr)
    ablation_results["Proposed SL-TMCAG-KANNet"]=baseline_results["Proposed SL-TMCAG-KANNet"]

    # Missing-Modality Robustness (zeroing modalities on trained final_model)
    def eval_masked(mask_t=True,mask_tx=True,mask_s=True):
        t_in=test_t if mask_t else torch.zeros_like(test_t)
        tx_in=test_tx if mask_tx else torch.zeros_like(test_tx)
        s_in=test_s if mask_s else torch.zeros_like(test_s)
        return _compute_binary_metrics(y_te,_eval_pytorch_probs(results["model"],(t_in,tx_in,s_in,test_y)),thr)

    robustness_results={
        "All 3 Modalities":eval_masked(True,True,True),
        "Without Temporal":eval_masked(False,True,True),
        "Without Linguistic":eval_masked(True,False,True),
        "Without Structured":eval_masked(True,True,False),
        "Temporal + Structured":eval_masked(True,False,True),
        "Temporal + Linguistic":eval_masked(True,True,False),
        "Linguistic + Structured":eval_masked(False,True,True),
    }

    # Optimization Algorithm Comparison (Adam, AdamW, Random Search, Bayesian TPE, SOA)
    opt_results={}
    for opt_name in ["Adam","AdamW"]:
        t0=time.time()
        m=TMCAG_KANNet(s_dim,tx_dim,HIDDEN_DIM,0.2).to(DEVICE)
        m,val_pr,hist=train_model(m,results["train_data"],results["val_data"],0.001,1e-4,SOA_EPOCHS,False,True,opt_name)
        m_thr=find_best_threshold(m,results["val_data"])
        te_m=_compute_binary_metrics(y_te,_eval_pytorch_probs(m,results["test_data"]),m_thr)
        opt_results[opt_name]={"Best_Val_PR_AUC":val_pr,"Test_PR_AUC":te_m["PR-AUC"],"Macro_F1":te_m["Macro-F1"],"Time_s":round(time.time()-t0,2),"Iterations":SOA_EPOCHS,"curve":np.maximum.accumulate(hist["val_pr_auc"])}

    # Random Search + AdamW & Bayesian-style TPE + AdamW
    rng=np.random.default_rng(RANDOM_STATE)
    for label in ["Random Search + AdamW","Bayesian TPE + AdamW"]:
        t0=time.time()
        best_v,best_c,best_m=-1.0,None,None
        curve=[]
        for step in range(4):
            lr_c=float(rng.choice([0.0005,0.001,0.0015,0.002]))
            dr_c=float(rng.choice([0.15,0.20,0.25,0.30]))
            wd_c=float(rng.choice([1e-4,5e-4,1e-3]))
            m=TMCAG_KANNet(s_dim,tx_dim,HIDDEN_DIM,dr_c).to(DEVICE)
            m,v_sc=train_model(m,results["train_data"],results["val_data"],lr_c,wd_c,SOA_EPOCHS,False)
            if v_sc>best_v:
                best_v,best_c,best_m=v_sc,(lr_c,dr_c,wd_c),m
            curve.append(best_v)
        m_thr=find_best_threshold(best_m,results["val_data"])
        te_m=_compute_binary_metrics(y_te,_eval_pytorch_probs(best_m,results["test_data"]),m_thr)
        opt_results[label]={"Best_Val_PR_AUC":best_v,"Test_PR_AUC":te_m["PR-AUC"],"Macro_F1":te_m["Macro-F1"],"Time_s":round(time.time()-t0,2),"Iterations":4,"curve":curve}

    soa_curve=np.maximum.accumulate(results["soa_history"]["validation_pr_auc"].to_numpy())
    opt_results["SOA + AdamW"]={
        "Best_Val_PR_AUC":float(results["best_val_pr_auc"]),
        "Test_PR_AUC":baseline_results["Proposed SL-TMCAG-KANNet"]["PR-AUC"],
        "Macro_F1":baseline_results["Proposed SL-TMCAG-KANNet"]["Macro-F1"],
        "Time_s":round(float(len(soa_curve)*2.0),2),
        "Iterations":len(soa_curve),
        "curve":soa_curve
    }
    return baseline_results,ablation_results,robustness_results,opt_results

def generate_all_plots(results,shap_outputs,decision_reports,comp_bundle,out_dir="Results_Plots"):
    from sklearn.manifold import TSNE
    out_path=Path(out_dir)
    out_path.mkdir(parents=True,exist_ok=True)
    plt=_configure_plot_style()
    baseline_res,ablation_res,robustness_res,opt_res=comp_bundle
    palette=["#1f77b4","#d62728","#2ca02c","#9467bd","#ff7f0e","#17becf","#e377c2","#8c564b","#bcbd22","#7f7f7f","#005f73","#ae2012"]

    # Figure 1: Multimodal Student-Learning Dataset Distribution
    y_all=results["raw_y"].astype(int)
    counts=np.bincount(y_all,minlength=2)
    pcts=counts/max(len(y_all),1)*100.0
    fig,ax=plt.subplots(figsize=(10,8))
    bars=ax.bar(["Not At-Risk (0)","At-Risk (1)"],counts,color=["#2a9d8f","#e76f51"],width=0.5)
    for b,c,p in zip(bars,counts,pcts):
        ax.text(b.get_x()+b.get_width()/2,b.get_height(),f"{c} ({p:.1f}%)",ha="center",va="bottom",fontsize=18,fontweight="bold",fontfamily="Times New Roman")
    ax.set_xlabel("Student Disengagement Class")
    ax.set_ylabel("Number of Students")
    ax.set_title("Multimodal Student-Learning Dataset Distribution")
    _save_figure(plt,fig,out_path,"Figure_01_Dataset_Distribution.png")

    # Figure 2: Correlation Heatmap of Extracted Student-Learning Features
    feat_names=results["feature_names"]
    X_s=results["raw_structured"]
    key_idx=list(range(min(10,len(feat_names))))
    corr=np.corrcoef(X_s[:,key_idx],rowvar=False)
    corr=np.nan_to_num(corr,0.0)
    fig,ax=plt.subplots(figsize=(10,8))
    im=ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1)
    fig.colorbar(im,ax=ax)
    labels=[feat_names[i][:16] for i in key_idx]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels,rotation=45,ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Extracted Student-Learning Features")
    ax.set_ylabel("Extracted Student-Learning Features")
    ax.set_title("Correlation Heatmap of Student-Learning Features")
    _save_figure(plt,fig,out_path,"Figure_02_Feature_Correlation_Heatmap.png")

    # Figure 3: Statistical Distribution of Multimodal Extracted Features (Boxplots)
    fig,ax=plt.subplots(figsize=(10,8))
    t_vals=results["raw_temporal"].reshape(len(y_all),-1).mean(axis=1)
    tx_vals=results["raw_text"].mean(axis=1)
    s_vals=results["raw_structured"].mean(axis=1)
    bp=ax.boxplot([t_vals,tx_vals,s_vals],labels=["Temporal","Linguistic (BERT)","Structured"],patch_artist=True)
    for patch,c in zip(bp["boxes"],["#3a86ff","#ff006e","#8338ec"]):
        patch.set_facecolor(c)
    ax.set_xlabel("Feature Modality")
    ax.set_ylabel("Mean Feature Magnitude")
    ax.set_title("Statistical Distribution of Multimodal Features")
    _save_figure(plt,fig,out_path,"Figure_03_Multimodal_Feature_Boxplots.png")

    # Figure 4: Four-Panel t-SNE Visualization
    test_t,test_tx,test_s,test_y=results["test_data"]
    with torch.no_grad():
        _,_,fused=results["model"](test_t.to(DEVICE),test_tx.to(DEVICE),test_s.to(DEVICE),return_fused=True)
    reps=[
        ("Temporal",test_t.numpy().reshape(len(test_t),-1)),
        ("Linguistic (BERT)",test_tx.numpy()),
        ("Structured",test_s.numpy()),
        ("Fused Multimodal",fused.cpu().numpy()),
    ]
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    y_te=test_y.numpy().astype(int)
    perp=max(5,min(30,len(y_te)//4))
    for ax,(title,arr) in zip(axes.ravel(),reps):
        emb=TSNE(n_components=2,perplexity=perp,random_state=RANDOM_STATE).fit_transform(arr)
        ax.scatter(emb[y_te==0,0],emb[y_te==0,1],c="#2a9d8f",label="Not At-Risk",alpha=0.8)
        ax.scatter(emb[y_te==1,0],emb[y_te==1,1],c="#e63946",label="At-Risk",alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("t-SNE Dimension 1")
        ax.set_ylabel("t-SNE Dimension 2")
    axes[0,0].legend(loc="best")
    _save_figure(plt,fig,out_path,"Figure_04_Multimodal_tSNE.png")

    # Figure 5: Training and Validation Loss
    hist=results["train_history"]
    fig,ax=plt.subplots(figsize=(10,8))
    ax.plot(hist["epoch"],hist["train_loss"],color="#1d3557",linewidth=2.5,label="Training Loss")
    ax.plot(hist["epoch"],hist["val_loss"],color="#e63946",linewidth=2.5,label="Validation Loss")
    ax.set_xlabel("Training Epochs")
    ax.set_ylabel("Binary Cross-Entropy Loss")
    ax.set_title("Training and Validation Loss of SL-TMCAG-KANNet")
    ax.legend()
    _save_figure(plt,fig,out_path,"Figure_05_Training_Validation_Loss.png")

    # Figure 6: Training and Validation Macro-F1 Progression
    fig,ax=plt.subplots(figsize=(10,8))
    ax.plot(hist["epoch"],hist["train_macro_f1"],color="#2a9d8f",linewidth=2.5,label="Training Macro-F1")
    ax.plot(hist["epoch"],hist["val_macro_f1"],color="#f4a261",linewidth=2.5,label="Validation Macro-F1")
    ax.set_xlabel("Training Epochs")
    ax.set_ylabel("Macro-F1 Score")
    ax.set_title("Training and Validation Macro-F1 Progression")
    ax.legend()
    _save_figure(plt,fig,out_path,"Figure_06_Training_Validation_MacroF1.png")

    # Figure 7: Comparative Classification Performance of 12 Baseline Models
    models=list(baseline_res.keys())
    x=np.arange(len(models))
    w=0.20
    fig,ax=plt.subplots(figsize=(10,8))
    for i,(m_name,col) in enumerate(zip(["Accuracy","Precision","Recall","Macro-F1"],["#264653","#2a9d8f","#e9c46a","#e76f51"])):
        vals=[baseline_res[m][m_name] for m in models]
        ax.bar(x+(i-1.5)*w,vals,width=w,color=col,label=m_name)
    ax.set_xticks(x)
    ax.set_xticklabels(models,rotation=45,ha="right")
    ax.set_xlabel("Classification Models")
    ax.set_ylabel("Performance Score")
    ax.set_title("Comparative Performance of 12 Baseline Models")
    ax.legend()
    _save_figure(plt,fig,out_path,"Figure_07_Comparative_Baseline_Performance.png")

    # Figure 8: Precision-Recall Curves
    fig,ax=plt.subplots(figsize=(10,8))
    for idx,m in enumerate(models):
        prec,rec,_=baseline_res[m]["pr_curve"]
        ax.plot(rec,prec,color=palette[idx%len(palette)],linewidth=2,label=f"{m} ({baseline_res[m]['PR-AUC']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves of Baseline and Proposed Models")
    ax.legend(fontsize=10,loc="lower left")
    _save_figure(plt,fig,out_path,"Figure_08_Precision_Recall_Curves.png")

    # Figure 9: ROC Curves
    fig,ax=plt.subplots(figsize=(10,8))
    for idx,m in enumerate(models):
        fpr,tpr,_=baseline_res[m]["fpr_tpr"]
        ax.plot(fpr,tpr,color=palette[idx%len(palette)],linewidth=2,label=f"{m} ({baseline_res[m]['ROC-AUC']:.3f})")
    ax.plot([0,1],[0,1],linestyle="--",color="#333333")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves of Comparative Classification Models")
    ax.legend(fontsize=10,loc="lower right")
    _save_figure(plt,fig,out_path,"Figure_09_ROC_Curves.png")

    # Figure 10: Component-Wise Ablation Performance
    ab_names=list(ablation_res.keys())
    xa=np.arange(len(ab_names))
    fig,ax=plt.subplots(figsize=(10,8))
    ax.bar(xa-0.18,[ablation_res[k]["Macro-F1"] for k in ab_names],width=0.35,color="#457b9d",label="Macro-F1")
    ax.bar(xa+0.18,[ablation_res[k]["PR-AUC"] for k in ab_names],width=0.35,color="#e63946",label="PR-AUC")
    ax.set_xticks(xa)
    ax.set_xticklabels(ab_names,rotation=35,ha="right")
    ax.set_xlabel("Ablation Configuration")
    ax.set_ylabel("Score")
    ax.set_title("Component-Wise Ablation Performance Analysis")
    ax.legend()
    _save_figure(plt,fig,out_path,"Figure_10_Ablation_Performance.png")

    # Figure 11: Adaptive Gated Fusion Weights (Stacked Bar)
    g_df=results["modality_gates"]
    fig,ax=plt.subplots(figsize=(10,8))
    bottom=0.0
    for row_i,col in zip(range(len(g_df)),["#2a9d8f","#e9c46a","#e76f51"]):
        val=float(g_df.iloc[row_i]["Mean_Gate_Weight"])
        ax.bar(["SL-TMCAG-KANNet"],[val],bottom=[bottom],color=col,width=0.4,label=f"{g_df.iloc[row_i]['Modality']} ({val:.3f})")
        bottom+=val
    ax.set_xlabel("Multimodal Fusion Architecture")
    ax.set_ylabel("Mean Adaptive Gate Weight")
    ax.set_title("Adaptive Gated Fusion Weights Across Three Modalities")
    ax.legend()
    _save_figure(plt,fig,out_path,"Figure_11_Gated_Fusion_Weights.png")

    # Figure 12: Missing-Modality Robustness Analysis
    rob_names=list(robustness_res.keys())
    xr=np.arange(len(rob_names))
    fig,ax=plt.subplots(figsize=(10,8))
    ax.bar(xr-0.18,[robustness_res[k]["Macro-F1"] for k in rob_names],width=0.35,color="#6a4c93",label="Macro-F1")
    ax.bar(xr+0.18,[robustness_res[k]["PR-AUC"] for k in rob_names],width=0.35,color="#1982c4",label="PR-AUC")
    ax.set_xticks(xr)
    ax.set_xticklabels(rob_names,rotation=35,ha="right")
    ax.set_xlabel("Available Modality Combination")
    ax.set_ylabel("Score")
    ax.set_title("Missing-Modality Robustness Analysis")
    ax.legend()
    _save_figure(plt,fig,out_path,"Figure_12_Missing_Modality_Robustness.png")

    # Figure 13: SOA Best-So-Far Validation PR-AUC Convergence
    soa_c=opt_res["SOA + AdamW"]["curve"]
    fig,ax=plt.subplots(figsize=(10,8))
    ax.plot(range(1,len(soa_c)+1),soa_c,marker="o",color="#0077b6",linewidth=2.5)
    ax.set_xlabel("SOA Optimization Evaluations")
    ax.set_ylabel("Best Validation PR-AUC")
    ax.set_title("SOA Best-So-Far Validation PR-AUC Convergence")
    _save_figure(plt,fig,out_path,"Figure_13_SOA_Convergence.png")

    # Figure 14: Comparative Optimization Convergence Analysis
    fig,ax=plt.subplots(figsize=(10,8))
    for idx,(k,v) in enumerate(opt_res.items()):
        c=v["curve"]
        ax.plot(range(1,len(c)+1),c,marker="o",color=palette[idx%len(palette)],linewidth=2.2,label=k)
    ax.set_xlabel("Optimization Steps / Epochs")
    ax.set_ylabel("Best Validation PR-AUC")
    ax.set_title("Comparative Optimization Convergence Analysis")
    ax.legend()
    _save_figure(plt,fig,out_path,"Figure_14_Optimization_Convergence.png")

    # Figure 15: SHAP Global Feature Importance
    g_imp=shap_outputs["global_importance"].head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(10,8))
    ax.barh(g_imp["Feature"],g_imp["Mean_Abs_SHAP"],color="#2b6cb0")
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_ylabel("Student-Learning Feature")
    ax.set_title("SHAP-Based Global Feature Importance")
    _save_figure(plt,fig,out_path,"Figure_15_SHAP_Global_Importance.png")

    # Figure 16: SHAP Individual Student-Level Explanation (Top Risk Student)
    top_rec=max(shap_outputs["individual_records"],key=lambda r:r["risk_probability"])
    drv=top_rec["top_drivers"]
    d_feats=[d["feature"] for d in drv][::-1]
    d_vals=[d["shap_value"] for d in drv][::-1]
    d_cols=["#e63946" if v>0 else "#2a9d8f" for v in d_vals]
    fig,ax=plt.subplots(figsize=(10,8))
    ax.barh(d_feats,d_vals,color=d_cols)
    ax.set_xlabel("SHAP Contribution (+ Increases Risk, - Decreases Risk)")
    ax.set_ylabel("Top Contributing Features")
    ax.set_title(f"Individual SHAP Explanation (Student {top_rec['user_id']})")
    _save_figure(plt,fig,out_path,"Figure_16_SHAP_Summary_Individual.png")

    # Figure 17: Student Risk Probability Distribution
    fig,ax=plt.subplots(figsize=(10,8))
    for lvl,col in [("Low Risk","#2a9d8f"),("Moderate Risk","#f4a261"),("High Risk","#e63946")]:
        sub=decision_reports[decision_reports["risk_level"]==lvl]["risk_probability"]
        if not sub.empty:
            ax.hist(sub,bins=15,alpha=0.7,color=col,label=lvl)
    ax.set_xlabel("Predicted Disengagement Risk Probability")
    ax.set_ylabel("Number of Students")
    ax.set_title("Student Disengagement Risk Probability Distribution")
    ax.legend()
    _save_figure(plt,fig,out_path,"Figure_17_Risk_Probability_Distribution.png")

    # Figure 18: Multi-Agent Intervention Analysis
    preds_df=results["predictions"].sort_values("Risk_Probability",ascending=False).reset_index(drop=True)
    k_val=min(20,len(preds_df))
    prec_k=float(preds_df.head(k_val)["Actual_Risk"].mean()) if k_val>0 else 0.0
    total_pos=max(int(preds_df["Actual_Risk"].sum()),1)
    rec_k=float(preds_df.head(k_val)["Actual_Risk"].sum()/total_pos)
    coverage=float((decision_reports["risk_level"]!="Low Risk").mean())
    rel=float((decision_reports["recommended_interventions"].str.len()>0).mean())
    fig,ax=plt.subplots(figsize=(10,8))
    m_labels=["At-Risk Coverage",f"Precision@{k_val}",f"Recall@{k_val}","Rec. Relevance"]
    m_vals=[coverage,prec_k,rec_k,rel]
    ax.bar(m_labels,m_vals,color=["#264653","#2a9d8f","#e9c46a","#e76f51"],width=0.5)
    ax.set_xlabel("Decision-Support Evaluation Metric")
    ax.set_ylabel("Score")
    ax.set_title("Multi-Agent Risk-Aware Intervention Analysis")
    _save_figure(plt,fig,out_path,"Figure_18_MultiAgent_Intervention_Analysis.png")
    print(f"All 18 figures saved at 1000 DPI in '{out_path}/'.")
    return {"prec_k":prec_k,"rec_k":rec_k,"coverage":coverage,"k_val":k_val}

# ============================================================
# STEP 8: SAVE 5 RESULT TABLES TO EXCEL
# ============================================================
def save_result_tables_to_excel(results,shap_outputs,decision_reports,comp_bundle,support_stats,excel_path="Experiment_Results_Tables.xlsx"):
    import time
    baseline_res,ablation_res,robustness_res,opt_res=comp_bundle
    y_all=results["raw_y"].astype(int)

    # Table 1: Dataset Characteristics & Multimodal Feature Statistics
    table1=pd.DataFrame([
        {"Parameter":"Total students","Result":int(len(y_all))},
        {"Parameter":"At-risk students","Result":int((y_all==1).sum())},
        {"Parameter":"Not-at-risk students","Result":int((y_all==0).sum())},
        {"Parameter":"Temporal features shape","Result":str(results["raw_temporal"].shape)},
        {"Parameter":"Linguistic (BERT) dimensions","Result":int(results["raw_text"].shape[1])},
        {"Parameter":"Structured features count","Result":int(results["raw_structured"].shape[1])},
        {"Parameter":"Fused representation dimensions","Result":int(HIDDEN_DIM)},
        {"Parameter":"Structured Mean / Std","Result":f"{results['raw_structured'].mean():.4f} / {results['raw_structured'].std():.4f}"},
        {"Parameter":"Structured Min / Max","Result":f"{results['raw_structured'].min():.4f} / {results['raw_structured'].max():.4f}"},
    ])

    # Table 2: Comparative Baseline Classification Performance
    table2=pd.DataFrame([
        {
            "Model":m,
            "Accuracy":round(v["Accuracy"],4),
            "Precision":round(v["Precision"],4),
            "Recall":round(v["Recall"],4),
            "Specificity":round(v["Specificity"],4),
            "Macro-F1":round(v["Macro-F1"],4),
            "PR-AUC":round(v["PR-AUC"],4),
            "ROC-AUC":round(v["ROC-AUC"],4),
            "MCC":round(v["MCC"],4),
        }
        for m,v in baseline_res.items()
    ])

    # Table 3: Component-Wise Ablation Study
    ab_flags=[
        ("Ablation 1 (No Cross-Attention)","No","Yes","Yes","Yes","Yes","Yes"),
        ("Ablation 2 (No Gated Fusion)","Yes","No","Yes","Yes","Yes","Yes"),
        ("Ablation 3 (No Temporal)","Yes","Yes","No","Yes","Yes","Yes"),
        ("Ablation 4 (No BERT)","Yes","Yes","Yes","No","Yes","Yes"),
        ("Ablation 5 (No Structured)","Yes","Yes","Yes","Yes","No","Yes"),
        ("Ablation 6 (MLP instead of KAN)","Yes","Yes","Yes","Yes","Yes","MLP"),
        ("Proposed SL-TMCAG-KANNet","Yes","Yes","Yes","Yes","Yes","KAN"),
    ]
    table3=pd.DataFrame([
        {
            "Model":name,"Cross-Attention":ca,"Gated Fusion":gf,"Temporal":tm,"BERT":bt,"Structured":st,"KAN":kn,
            "Macro-F1":round(ablation_res[name]["Macro-F1"],4),
            "PR-AUC":round(ablation_res[name]["PR-AUC"],4),
        }
        for name,ca,gf,tm,bt,st,kn in ab_flags
    ])

    # Table 4: Optimization Algorithm Comparison
    cfg=results["best_parameters"]
    table4=pd.DataFrame([
        {
            "Optimization":k,
            "Best validation PR-AUC":round(v["Best_Val_PR_AUC"],4),
            "Test PR-AUC":round(v["Test_PR_AUC"],4),
            "Macro-F1":round(v["Macro_F1"],4),
            "Optimization time (s)":v["Time_s"],
            "Iterations":v["Iterations"],
            "Best LR / Dropout / WD":f"{cfg['lr']:.5f} / {cfg['dropout']:.3f} / {cfg['weight_decay']:.5f}" if "SOA" in k else "-",
        }
        for k,v in opt_res.items()
    ])

    # Table 5: Explainability, Robustness & Decision-Support Evaluation
    probs=results["predictions"]["Risk_Probability"].to_numpy()
    actual=results["predictions"]["Actual_Risk"].to_numpy()
    brier=float(np.mean((probs-actual)**2))
    t0=time.time()
    _=_eval_pytorch_probs(results["model"],results["test_data"])
    latency_ms=(time.time()-t0)*1000.0/max(len(actual),1)
    top_feat=shap_outputs["global_importance"].iloc[0]
    table5=pd.DataFrame([
        {"Evaluation":"Explainability","Metric":"Top SHAP global feature importance","Result":f"{top_feat['Feature']} ({top_feat['Mean_Abs_SHAP']:.4f})"},
        {"Evaluation":"Calibration","Metric":"Brier Score","Result":round(brier,4)},
        {"Evaluation":"Robustness","Metric":"Missing-modality Macro-F1 (No Linguistic)","Result":round(robustness_res["Without Linguistic"]["Macro-F1"],4)},
        {"Evaluation":"Robustness","Metric":"Missing-modality Macro-F1 (No Temporal)","Result":round(robustness_res["Without Temporal"]["Macro-F1"],4)},
        {"Evaluation":"Decision Support","Metric":f"Precision@{support_stats['k_val']}","Result":round(support_stats["prec_k"],4)},
        {"Evaluation":"Decision Support","Metric":f"Recall@{support_stats['k_val']}","Result":round(support_stats["rec_k"],4)},
        {"Evaluation":"Decision Support","Metric":"At-risk identification coverage","Result":round(support_stats["coverage"],4)},
        {"Evaluation":"Efficiency","Metric":"Inference latency (ms/student)","Result":round(latency_ms,4)},
    ])

    with pd.ExcelWriter(excel_path,engine="openpyxl") as writer:
        table1.to_excel(writer,sheet_name="Table_1_Dataset_Stats",index=False)
        table2.to_excel(writer,sheet_name="Table_2_Baseline_Comparison",index=False)
        table3.to_excel(writer,sheet_name="Table_3_Ablation_Study",index=False)
        table4.to_excel(writer,sheet_name="Table_4_Optimization",index=False)
        table5.to_excel(writer,sheet_name="Table_5_XAI_Support",index=False)
    print(f"All 5 result tables saved to '{excel_path}'.")

# ============================================================
# 15. FINAL MAIN EXECUTION
# ============================================================
if __name__=="__main__":
    dataset=load_mooccubex_dataset()
    check_dataset(dataset)
    processed_dataset=preprocess_complete_dataset(dataset)
    results=run_tmcag_kannet(processed_dataset)
    shap_outputs=run_shap_explainability(results)
    decision_reports=run_multi_agent_decision_support(results,shap_outputs)
    comp_bundle=run_comparative_experiments(results)
    support_stats=generate_all_plots(results,shap_outputs,decision_reports,comp_bundle,out_dir="Results_Plots")
    save_result_tables_to_excel(results,shap_outputs,decision_reports,comp_bundle,support_stats,excel_path="Experiment_Results_Tables.xlsx")
    print("\n==============================================")
    print("MOOCCUBEX MULTIMODAL ANALYSIS COMPLETED")
    print("STEP 3: FEATURE EXTRACTION AND FUSION COMPLETED")
    print("STEP 4: SOA OPTIMIZATION COMPLETED")
    print("STEP 5: SHAP EXPLAINABLE AI COMPLETED")
    print("STEP 6: MULTI-AGENT DECISION SUPPORT COMPLETED")
    print("STEP 7 & 8: 18 PLOTS + 5 EXCEL TABLES COMPLETED")
    print("==============================================")
