import readline from 'readline';
import { CLIENT_RENEG_LIMIT } from 'tls';

const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
});

rl.question('What is your name? ', (answer) => {
    console.log("Hi", answer);
    rl.close();
});