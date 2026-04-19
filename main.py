from utils import read_video, save_video
from trackers import Tracker
import cv2
import numpy as np
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistance_Estimator


INPUT_VIDEO_PATH = 'input_videos/test.mp4'
MODEL_PATH = 'models/best.pt'
TRACK_STUB_PATH = 'stubs/track_stubs_test.pkl'
CAMERA_MOVEMENT_STUB_PATH = 'stubs/camera_movement_stub_test.pkl'
OUTPUT_VIDEO_PATH = 'output_videos/test_output_video.avi'


def process_video(
    input_video_path=INPUT_VIDEO_PATH,
    output_video_path=OUTPUT_VIDEO_PATH,
    model_path=MODEL_PATH,
    track_stub_path=TRACK_STUB_PATH,
    camera_movement_stub_path=CAMERA_MOVEMENT_STUB_PATH,
    read_track_stub=True,
    read_camera_movement_stub=True,
    status_callback=None,
):
    def update_status(message):
        if status_callback is not None:
            status_callback(message)

    # Read Video
    update_status('Reading video')
    video_frames = read_video(input_video_path)
    if not video_frames:
        raise ValueError(f'No frames could be read from {input_video_path}')

    # Initialize Tracker
    update_status('Loading YOLO model')
    tracker = Tracker(model_path)

    update_status('Tracking players, referees, and ball')
    tracks = tracker.get_object_tracks(video_frames,
                                       read_from_stub=read_track_stub,
                                       stub_path=track_stub_path)
    # Get object positions 
    update_status('Adding object positions')
    tracker.add_position_to_tracks(tracks)

    # camera movement estimator
    update_status('Estimating camera movement')
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(video_frames,
                                                                                read_from_stub=read_camera_movement_stub,
                                                                                stub_path=camera_movement_stub_path)
    camera_movement_estimator.add_adjust_positions_to_tracks(tracks,camera_movement_per_frame)


    # View Trasnformer
    update_status('Applying view transform')
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)

    # Interpolate Ball Positions
    update_status('Interpolating ball positions')
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # Speed and distance estimator
    update_status('Estimating speed and distance')
    speed_and_distance_estimator = SpeedAndDistance_Estimator()
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    # Assign Player Teams
    update_status('Assigning teams')
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0], 
                                    tracks['players'][0])
    
    for frame_num, player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num],   
                                                 track['bbox'],
                                                 player_id)
            tracks['players'][frame_num][player_id]['team'] = team 
            tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]

    
    # Assign Ball Aquisition
    update_status('Assigning ball control')
    player_assigner =PlayerBallAssigner()
    team_ball_control= []
    for frame_num, player_track in enumerate(tracks['players']):
        ball_bbox = tracks['ball'][frame_num][1]['bbox']
        assigned_player = player_assigner.assign_ball_to_player(player_track, ball_bbox)

        if assigned_player != -1:
            tracks['players'][frame_num][assigned_player]['has_ball'] = True
            team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])
        else:
            team_ball_control.append(team_ball_control[-1] if team_ball_control else 1)
    team_ball_control= np.array(team_ball_control)


    # Draw output 
    ## Draw object Tracks
    update_status('Drawing annotations')
    output_video_frames = tracker.draw_annotations(video_frames, tracks,team_ball_control)

    ## Draw Camera movement
    output_video_frames = camera_movement_estimator.draw_camera_movement(output_video_frames,camera_movement_per_frame)

    ## Draw Speed and Distance
    speed_and_distance_estimator.draw_speed_and_distance(output_video_frames,tracks)

    # Save video
    update_status('Saving output video')
    save_video(output_video_frames, output_video_path)
    update_status('Done')
    return output_video_path


def main():
    process_video()

if __name__ == '__main__':
    main()
