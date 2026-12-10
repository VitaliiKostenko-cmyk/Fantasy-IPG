import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from studio_controller import route_command, ProjectMemory, approve_task

class StudioTests(unittest.TestCase):
    def test_routes(self):
        for prompt,action in [('Продовжуй!','resume'),('Затверджую','approve'),('Стоп','stop'),('Виправ помилки','develop'),("Запам'ятай стиль",'remember'),('Привіт','chat')]:
            self.assertEqual(route_command(prompt)[0],action)
    def test_memory(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'project.json'
            ProjectMemory(path).add('requirement','стиль')
            self.assertEqual(ProjectMemory(path).load(),[{'kind':'requirement','text':'стиль'}])
    def test_child_approval(self):
        tasks=[dict(id='p',goal='parent',status='review'),dict(id='c',root_id='p',goal='child',status='review')]
        agent=SimpleNamespace(data={'tasks':tasks},save=lambda:None)
        approve_task(agent)
        self.assertEqual(tasks[1]['status'],'approved')
        approve_task(agent)
        self.assertEqual(tasks[0]['status'],'approved')
    def test_no_implicit_approval(self):
        tasks=[dict(id='a',goal='a',status='review'),dict(id='b',goal='b',status='review')]
        agent=SimpleNamespace(data={'tasks':tasks},save=lambda:None)
        approve_task(agent)
        self.assertTrue(all(t['status']=='review' for t in tasks))
