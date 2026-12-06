import { expect, it } from 'vitest';
import { robotProblems } from './RobotPickPage';

const base = {
  name: 'elrobot-7v4', description: '', arm_id: '5B61037142', active: true, connected: true, arm_calibrated: true,
  uncalibrated_motors: [], calib_dir: 'calib/elrobot-7v4', calibration: { stereo: true, hand_eye: true, self_mask: true },
};

it('a ready robot has nothing to fix', () => {
  expect(robotProblems(base, true)).toEqual([]);
});

it('names what the active robot still needs, with its --robot flag', () => {
  const p = robotProblems({ ...base, arm_calibrated: false, uncalibrated_motors: [7], calibration: { stereo: false, hand_eye: true, self_mask: false } }, true);
  expect(p[0]).toMatch(/motor 7/);
  expect(p[1]).toMatch(/calib-capture --fresh --robot elrobot-7v4/);
  expect(p[2]).toMatch(/self-mask --robot elrobot-7v4/);
  expect(robotProblems({ ...base, connected: false }, true)[0]).toMatch(/not on the station/);
  expect(robotProblems(base, false)[0]).toMatch(/not answering/);
});

it('asks to set the arm to Follower when it is a leader', () => {
  expect(robotProblems({ ...base, arm_role: 'leader', arm_role_source: 'voltage' }, true)[0])
    .toMatch(/set as a leader \(guessed from its supply voltage\).*Role to Follower/);
  expect(robotProblems({ ...base, arm_role: 'follower', arm_role_source: 'station' }, true)).toEqual([]);
});
